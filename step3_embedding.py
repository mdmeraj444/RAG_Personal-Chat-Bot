import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "Data"

MANIFEST_FILE = PROJECT_DIR / "processed_files.json"

INDEX_NAME = "agentic-ai-rag"

EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"

EMBEDDING_DIMENSION = 2048

METRIC = "cosine"

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 200

UPLOAD_BATCH_SIZE = 32

INDEX_READY_TIMEOUT = 120


# --------------------------------------------------
# CALCULATE FILE HASH
# --------------------------------------------------

def file_hash(filepath):

    sha256 = hashlib.sha256()

    with open(filepath, "rb") as f:

        for block in iter(
            lambda: f.read(65536),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

def load_manifest():

    if MANIFEST_FILE.exists():

        with open(
            MANIFEST_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    return {}


# --------------------------------------------------
# SAVE MANIFEST
# --------------------------------------------------

def save_manifest(manifest):

    with open(
        MANIFEST_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            manifest,
            f,
            indent=4
        )


# --------------------------------------------------
# LOAD AND CHUNK ONE PDF ONLY
# --------------------------------------------------

def load_and_chunk_pdf(filepath):

    print(
        f"\nProcessing: {filepath.name}"
    )

    pages = PyPDFLoader(
        str(filepath)
    ).load()

    text_pages = []

    for page in pages:

        page.metadata["source"] = filepath.name

        if page.page_content.strip():
            text_pages.append(page)

    print(
        f"Loaded: {len(pages)} pages "
        f"({len(text_pages)} with text)"
    )

    if not text_pages:

        print(
            f"No text found in {filepath.name}"
        )

        return []


    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True
    )


    chunks = splitter.split_documents(
        text_pages
    )


    print(
        f"Created: {len(chunks)} chunks"
    )

    return chunks


# --------------------------------------------------
# CREATE CHUNK ID
# --------------------------------------------------

def chunk_id(chunk):

    identity = json.dumps(
        [
            chunk.metadata["source"],
            chunk.metadata.get("page"),
            chunk.metadata.get("start_index"),
            chunk.page_content,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# CONNECT TO PINECONE
# --------------------------------------------------

def connect_index(pc):

    if not pc.has_index(INDEX_NAME):

        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        print(
            f"Created Pinecone index: "
            f"{INDEX_NAME}"
        )

    else:

        print(
            f"Reusing Pinecone index: "
            f"{INDEX_NAME}"
        )


    deadline = (
        time.monotonic()
        + INDEX_READY_TIMEOUT
    )


    while True:

        description = pc.describe_index(
            name=INDEX_NAME
        )


        if (
            description.dimension
            != EMBEDDING_DIMENSION
            or description.metric
            != METRIC
        ):

            raise ValueError(
                f"Index configuration mismatch. "
                f"Expected dimension="
                f"{EMBEDDING_DIMENSION}, "
                f"metric={METRIC}."
            )


        if description.status["ready"]:

            print("Index is ready!")

            return pc.Index(
                host=description.host
            )


        if time.monotonic() >= deadline:

            raise TimeoutError(
                f"Index '{INDEX_NAME}' "
                f"was not ready within "
                f"{INDEX_READY_TIMEOUT} seconds."
            )


        time.sleep(2)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    # Load API keys
    env_path = PROJECT_DIR / ".env"

    load_dotenv(
        dotenv_path=env_path,
        encoding="utf-8-sig"
    )


    required_keys = (
        "NVIDIA_API_KEY",
        "PINECONE_API_KEY"
    )


    missing_keys = [
        key
        for key in required_keys
        if not os.getenv(key, "").strip()
    ]


    if missing_keys:

        raise RuntimeError(
            "Missing API keys: "
            + ", ".join(missing_keys)
        )


    # ----------------------------------------------
    # Check Data directory
    # ----------------------------------------------

    if not DATA_DIR.is_dir():

        raise FileNotFoundError(
            f"Data folder not found: "
            f"{DATA_DIR}"
        )


    pdf_files = sorted(
        DATA_DIR.glob("*.pdf")
    )


    if not pdf_files:

        raise FileNotFoundError(
            "No PDFs found."
        )


    # ----------------------------------------------
    # Load processing history
    # ----------------------------------------------

    manifest = load_manifest()


    # ----------------------------------------------
    # Embedding
    # ----------------------------------------------

    embedding = NVIDIAEmbeddings(
        model=EMBEDDING_MODEL,
        truncate="END"
    )


    # ----------------------------------------------
    # Pinecone
    # ----------------------------------------------

    pc = Pinecone(
        api_key=os.environ[
            "PINECONE_API_KEY"
        ]
    )


    index = connect_index(pc)


    vector_store = PineconeVectorStore(
        index=index,
        embedding=embedding
    )


    new_files = 0


    # ----------------------------------------------
    # Process PDFs
    # ----------------------------------------------

    for filepath in pdf_files:

        filename = filepath.name

        current_hash = file_hash(
            filepath
        )


        # ------------------------------------------
        # Already processed?
        # ------------------------------------------

        if (
            filename in manifest
            and manifest[filename]["hash"]
            == current_hash
        ):

            print(
                f"Skipping unchanged PDF: "
                f"{filename}"
            )

            continue


        # ------------------------------------------
        # Load ONLY new/changed PDF
        # ------------------------------------------

        chunks = load_and_chunk_pdf(
            filepath
        )


        if not chunks:
            continue


        chunk_ids = [
            chunk_id(chunk)
            for chunk in chunks
        ]


        # ------------------------------------------
        # If PDF changed, remove its OLD chunks
        # ------------------------------------------

        if filename in manifest:

            old_ids = manifest[
                filename
            ].get(
                "vector_ids",
                []
            )

            if old_ids:

                print(
                    f"Removing old vectors for "
                    f"{filename}..."
                )

                index.delete(
                    ids=old_ids
                )


        # ------------------------------------------
        # Upload chunks
        # ------------------------------------------

        print(
            f"Creating embeddings for "
            f"{filename}..."
        )


        for start in range(
            0,
            len(chunks),
            UPLOAD_BATCH_SIZE
        ):

            batch = chunks[
                start:
                start + UPLOAD_BATCH_SIZE
            ]

            batch_ids = chunk_ids[
                start:
                start + UPLOAD_BATCH_SIZE
            ]


            vector_store.add_documents(
                documents=batch,
                ids=batch_ids
            )


            print(
                f"Uploaded "
                f"{min(start + len(batch), len(chunks))}"
                f"/{len(chunks)} chunks"
            )


        # ------------------------------------------
        # Save processing information
        # ------------------------------------------

        manifest[filename] = {
            "hash": current_hash,
            "vector_ids": chunk_ids
        }


        # Save immediately after successful PDF
        save_manifest(manifest)

        new_files += 1


        print(
            f"Completed: {filename}"
        )


    # ----------------------------------------------
    # Final result
    # ----------------------------------------------

    if new_files == 0:

        print(
            "\nNo new or changed PDFs found."
        )

    else:

        print(
            f"\nDone: {new_files} "
            f"new/changed PDF(s) indexed."
        )


if __name__ == "__main__":
    main()
