import os
import json
import time
import shutil
import pypdf
import hashlib
import multiprocessing
import logging
from typing import List

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from watchdog.observers.polling import PollingObserver
from watchdog.events import FileSystemEventHandler

# --- CONFIG LOADING ---
def load_config():
    with open('config.json', 'r') as f:
        config = json.load(f)
    config['workspace_path'] = os.path.expanduser(config['workspace_path'])
    return config

CONF = load_config()

# Directories
DB_DIR = os.path.join(CONF['workspace_path'], "VectorDB")
INPUT_DIR = os.path.join(CONF['workspace_path'], "Input")
OUTPUT_DIR = os.path.join(CONF['workspace_path'], "Output")
ARCHIVE_DIR = os.path.join(CONF['workspace_path'], "Archive")
ERROR_DIR = os.path.join(CONF['workspace_path'], "Errors")

for d in [INPUT_DIR, OUTPUT_DIR, ARCHIVE_DIR, ERROR_DIR, DB_DIR]:
    os.makedirs(d, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG if CONF['debug'] else logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)

# --- DATA SCHEMA & PARSER ---
class DocumentReport(BaseModel):
    subject: str = Field(description="The primary topic or summary of the document")
    action_items: List[str] = Field(description="A list of specific tasks or requirements found")
    urgency: str = Field(description="Priority: High, Medium, or Low")

parser = PydanticOutputParser(pydantic_object=DocumentReport)

def get_file_hash(file_path):
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(8192), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

# --- WORKER PROCESS ---
def worker_loop(task_queue):
    embeddings = OllamaEmbeddings(model=CONF.get('embed_model', CONF['model_name']))
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    llm = ChatOllama(
        model=CONF['model_name'], 
        format="json", 
        temperature=0,
        keep_alive="10m"
    )

    logging.info(f"Worker PID {os.getpid()} online.")

    while True:
        file_path = task_queue.get()
        if file_path is None: break 
        
        filename = os.path.basename(file_path)
        file_hash = None
        
        retries = CONF['retry_attempts']
        while retries > 0:
            try:
                file_hash = get_file_hash(file_path)
                break
            except (IOError, OSError):
                retries -= 1
                time.sleep(1)
        
        if not file_hash:
            shutil.move(file_path, os.path.join(ERROR_DIR, filename))
            continue

        try:
            existing = vectorstore.get(where={"file_hash": file_hash}, limit=1)
            if existing['ids']:
                logging.info(f"Skipping Duplicate: {filename}")
                shutil.move(file_path, os.path.join(ARCHIVE_DIR, f"DUP_{filename}"))
                continue

            reader = pypdf.PdfReader(file_path)
            raw_text = " ".join([p.extract_text() for p in reader.pages])
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = text_splitter.split_text(raw_text)
            
            docs = [Document(page_content=c, metadata={"file_hash": file_hash, "source": filename}) for c in chunks]
            vectorstore.add_documents(docs)

            retriever = vectorstore.as_retriever(
                search_kwargs={"k": 5, "filter": {"file_hash": file_hash}}
            )
            context_docs = retriever.invoke("Identify the subject, specific tasks, and priority level.")
            context_str = "\n\n".join([d.page_content for d in context_docs])

            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a highly precise Legal and Operations Assistant. "
                           "Your goal is to extract structured data from documents accurately.\n"
                           "{format_instructions}"),
                ("user", "Context from the document:\n{context}\n\nAnalyze this document and provide the report.")
            ])

            chain = prompt | llm | parser
            
            report = chain.invoke({
                "context": context_str,
                "format_instructions": parser.get_format_instructions()
            })

            out_name = f"{filename}_{file_hash[:8]}.json"
            with open(os.path.join(OUTPUT_DIR, out_name), "w") as f:
                json.dump(report.model_dump(), f, indent=4)

            if report.urgency.lower() == "high":
                urgent_path = os.path.join(os.path.expanduser("~/Desktop"), f"URGENT_{filename}.txt")
                with open(urgent_path, "w") as f:
                    f.write(f"URGENT ACTION REQUIRED\nFile: {filename}\nSubject: {report.subject}\nTasks: {', '.join(report.action_items)}")
                logging.warning(f"!!! HIGH URGENCY detected for {filename}. Alert created on Desktop.")

            shutil.move(file_path, os.path.join(ARCHIVE_DIR, filename))
            logging.info(f"Completed: {filename}")

        except Exception as e:
            logging.error(f"Failed {filename}: {str(e)}")
            shutil.move(file_path, os.path.join(ERROR_DIR, filename))

# --- WATCHER ---
class DropzoneHandler(FileSystemEventHandler):
    def __init__(self, queue): self.queue = queue
    def on_created(self, event):
        if not event.is_directory and event.src_path.lower().endswith(".pdf"):
            self.queue.put(event.src_path)
    def on_moved(self, event):
        if not event.is_directory and event.dest_path.lower().endswith(".pdf"):
            self.queue.put(event.dest_path)

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    task_queue = multiprocessing.Queue()
    
    processes = [multiprocessing.Process(target=worker_loop, args=(task_queue,)) for _ in range(CONF['num_workers'])]
    for p in processes: p.start()

    # Startup Scan
    for f in os.listdir(INPUT_DIR):
        if f.lower().endswith(".pdf"):
            task_queue.put(os.path.abspath(os.path.join(INPUT_DIR, f)))

    observer = PollingObserver()
    observer.schedule(DropzoneHandler(task_queue), INPUT_DIR, recursive=False)
    observer.start()

    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        for _ in range(CONF['num_workers']): task_queue.put(None)
        for p in processes: p.join()
    observer.join()