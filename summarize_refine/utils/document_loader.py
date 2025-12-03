"""Document loading utilities supporting URLs, files, and raw text."""

import os
import tempfile
import asyncio
from typing import List, Tuple, Optional
from pathlib import Path
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader, 
    CSVLoader, 
    JSONLoader, 
    UnstructuredWordDocumentLoader, 
    UnstructuredPowerPointLoader, 
    UnstructuredExcelLoader, 
    PyPDFLoader, 
    UnstructuredMarkdownLoader,
    WebBaseLoader
)
from langchain_community.document_loaders.base import BaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import aiohttp
import aiofiles


def is_url(text: str) -> bool:
    """Check if the input is a valid URL."""
    try:
        result = urlparse(text)
        return all([result.scheme, result.netloc])
    except:
        return False


def is_file_path(text: str) -> bool:
    """Check if the input is a valid file path."""
    return os.path.exists(text)


def get_file_extension(path: str) -> str:
    """Get the file extension from a path or URL."""
    if is_url(path):
        parsed = urlparse(path)
        path_part = parsed.path
        
        # Check for numeric endings
        import re
        if re.search(r'\.\d+$', path_part):
            return '[0-9]+'
            
        if path_part.endswith('.cms') and parsed.query:
            return '.cms?'
            
        if parsed.query:
            return '?'
        
        path_ext = Path(parsed.path).suffix.lower()
        if path_ext:
            return path_ext
        
        return ""
    else:
        return Path(path).suffix.lower()


async def download_file_async(url: str) -> str:
    """Download a file from URL to a temporary file and return its path."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers, allow_redirects=True) as response:
                if response.status != 200:
                    raise ValueError(f"HTTP error {response.status} occurred while downloading file")
                
                filename = None
                if 'Content-Disposition' in response.headers:
                    import re
                    cd = response.headers['Content-Disposition']
                    filename_match = re.findall("filename=(.+)", cd)
                    if filename_match:
                        filename = filename_match[0].strip('"')
                
                if not filename:
                    filename = Path(urlparse(url).path).name or "downloaded_file"
                
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix)
                temp_path = temp_file.name
                
                async with aiofiles.open(temp_path, 'wb') as f:
                    async for chunk in response.content.iter_chunked(8192):
                        await f.write(chunk)
                
                return temp_path
                
    except aiohttp.ClientError as e:
        raise ValueError(f"Network error occurred while downloading file: {str(e)}")


class RawTextLoader:
    """Loader for raw text content."""
    
    def __init__(self, text: str):
        self.text = text
        
    def load(self) -> List[Document]:
        return [Document(page_content=self.text)]
        
    async def alazy_load(self):
        yield Document(page_content=self.text)


class ChunkedLoader:
    """Wrapper loader that chunks documents using RecursiveCharacterTextSplitter."""
    
    def __init__(
        self, 
        base_loader: BaseLoader, 
        source_info: str, 
        chunk_size: int, 
        chunk_overlap: int, 
        debug: bool,
        max_source_length: Optional[int] = None
    ):
        self.base_loader = base_loader
        self.source_info = source_info
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.debug = debug
        self.max_source_length = max_source_length
        
    def load(self) -> List[Document]:
        docs = self.base_loader.load()
        return asyncio.run(self._process_docs(docs))
    
    async def alazy_load(self) -> List[Document]:
        """Asynchronous version of load that supports lazy loading."""
        if hasattr(self.base_loader, 'alazy_load'):
            if self.debug:
                print(f"Loading documents asynchronously from {self.source_info}")
            docs_list = []
            try:
                alazy_load_result = self.base_loader.alazy_load()
                
                if hasattr(alazy_load_result, '__aiter__'):
                    async for doc in alazy_load_result:
                        docs_list.append(doc)
                else:
                    result = await alazy_load_result
                    if isinstance(result, list):
                        docs_list.extend(result)
                    else:
                        docs_list.append(result)
            except Exception as e:
                if self.debug:
                    import traceback
                    traceback.print_exc()
                raise ValueError(f"Failed to load content from {self.source_info}")
            docs = docs_list
        else:
            if self.debug:
                print(f"Loading documents synchronously from {self.source_info}")
            docs = self.base_loader.load()
        
        if not isinstance(docs, list):
            docs = [docs]
            
        return await self._process_docs(docs)

    def _merge_documents(self, docs: List[Document]) -> Optional[Document]:
        """Merge multiple documents into a single document."""
        if not docs:
            return None
        
        combined_content = "\n\n".join(doc.page_content for doc in docs)
        metadata = docs[0].metadata if docs[0].metadata else {}
        metadata["merged_docs_count"] = len(docs)
        
        return Document(page_content=combined_content, metadata=metadata)

    async def _process_docs(self, docs: List[Document]) -> List[Document]:
        """Process documents by applying length limit and splitting into chunks."""
        if self.debug:
            print(f"Processing {len(docs)} documents from {self.source_info}")
        
        if len(docs) > 1:
            merged_doc = self._merge_documents(docs)
            docs = [merged_doc] if merged_doc else []
        
        if self.max_source_length is not None and self.max_source_length > 0:
            for doc in docs:
                if len(doc.page_content) > self.max_source_length:
                    doc.page_content = doc.page_content[:self.max_source_length]
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            strip_whitespace=True,
            add_start_index=True,
            is_separator_regex=False
        )
        
        processed_docs = []
        for doc in docs:
            try:
                splits = text_splitter.split_text(doc.page_content)
                
                for i, split_content in enumerate(splits):
                    new_metadata = doc.metadata.copy() if doc.metadata else {}
                    
                    if is_url(self.source_info):
                        new_metadata["url"] = self.source_info
                    
                    new_metadata["chunk_info"] = {
                        "chunk_index": i + 1,
                        "total_chunks": len(splits),
                        "chunk_size": self.chunk_size,
                        "chunk_overlap": self.chunk_overlap,
                        "actual_chunk_length": len(split_content)
                    }
                    
                    split_doc = Document(
                        page_content=split_content,
                        metadata=new_metadata
                    )
                    processed_docs.append(split_doc)
            
            except Exception as e:
                if doc.metadata is None:
                    doc.metadata = {}
                doc.metadata["chunk_info"] = {
                    "chunk_index": 1,
                    "total_chunks": 1,
                    "split_error": str(e)
                }
                processed_docs.append(doc)
        
        return processed_docs


# Map file extensions to loader functions
LOADER_MAPPING = {
    ".txt": lambda path: TextLoader(path),
    ".md": lambda path: UnstructuredMarkdownLoader(path),
    ".log": lambda path: TextLoader(path),
    ".pdf": lambda path: PyPDFLoader(path),
    ".doc": lambda path: UnstructuredWordDocumentLoader(path),
    ".docx": lambda path: UnstructuredWordDocumentLoader(path),
    ".ppt": lambda path: UnstructuredPowerPointLoader(path),
    ".pptx": lambda path: UnstructuredPowerPointLoader(path),
    ".xlsx": lambda path: UnstructuredExcelLoader(path),
    ".xls": lambda path: UnstructuredExcelLoader(path),
    ".csv": lambda path: CSVLoader(path),
    ".json": lambda path: JSONLoader(path),
}

# Extensions handled by web loaders
WEB_PARSEABLE_EXTENSIONS = {
    '.html', '.htm', '.asp', '.aspx', '.jsp', '.php', '.xml', 
    '.shtml', '.xhtml', '[0-9]+', '.cms?', '?', ''
}


class FirecrawlWebLoader(BaseLoader):
    """Web loader using Firecrawl API with fallback to WebBaseLoader."""
    
    def __init__(self, url: str, timeout: int):
        self.url = url
        self.timeout = timeout

    def load(self) -> List[Document]:
        raise NotImplementedError("Use alazy_load for async loading")
        
    async def alazy_load(self):
        try:
            from firecrawl import FirecrawlApp
            
            api_key = os.getenv("FIRECRAWL_API_KEY")
            if not api_key:
                # Fallback to WebBaseLoader if no API key
                web_loader = WebBaseLoader(web_path=self.url)
                async for doc in web_loader.alazy_load():
                    yield doc
                return
            
            app = FirecrawlApp(api_key=api_key)
            params = {
                "formats": ['markdown'],
                "onlyMainContent": True,
            }
            
            async with asyncio.timeout(self.timeout):
                loop = asyncio.get_event_loop()
                scrape_result = await loop.run_in_executor(
                    None, 
                    lambda: app.scrape_url(self.url, params=params)
                )
                
                if scrape_result:
                    page_content = scrape_result.get('markdown', '')
                    metadata = {k: v for k, v in scrape_result.items() if k != 'markdown'}
                    
                    if page_content:
                        yield Document(page_content=page_content, metadata=metadata)
                        
        except Exception:
            # Fallback to WebBaseLoader
            web_loader = WebBaseLoader(web_path=self.url)
            async for doc in web_loader.alazy_load():
                yield doc


class SimpleWebLoader(BaseLoader):
    """Simple web loader using WebBaseLoader."""
    
    def __init__(self, url: str, timeout: int):
        self.url = url
        self.timeout = timeout

    def load(self) -> List[Document]:
        loader = WebBaseLoader([self.url])
        return loader.load()
        
    async def alazy_load(self):
        loader = WebBaseLoader(web_path=self.url)
        async for doc in loader.alazy_load():
            yield doc


async def create_web_loader(source: str, web_timeout: int, loader_type: str) -> Tuple[BaseLoader, str]:
    """Create a web loader for the given source."""
    if loader_type == "FirecrawlLoader":
        loader = FirecrawlWebLoader(url=source, timeout=web_timeout)
    else:
        loader = SimpleWebLoader(url=source, timeout=web_timeout)
    return loader, loader.__class__.__name__


async def get_document_loader(
    source: str,
    max_source_length: int,
    chunk_size: int,
    chunk_overlap: int,
    debug: bool = False,
    web_timeout: int = 20,
    loader_type: str = "FirecrawlLoader"
) -> Tuple[ChunkedLoader, Optional[str], str]:
    """
    Get the appropriate loader for a given source (file path, URL, or raw text).
    Documents will be split into chunks based on the provided parameters.
    
    Args:
        source: File path, URL, or raw text content
        max_source_length: Maximum length of source content
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        debug: Enable debug output
        web_timeout: Timeout for web requests
        loader_type: Type of web loader ("FirecrawlLoader" or "SimpleWebLoader")
        
    Returns:
        Tuple of (ChunkedLoader, temp_path or None, loader_type)
    """
    temp_path = None
    base_loader = None
    file_path = source
    
    try:
        if is_url(source):
            ext = get_file_extension(source)
            
            if not ext or ext.lower() in WEB_PARSEABLE_EXTENSIONS:
                base_loader, loader_type = await create_web_loader(source, web_timeout, loader_type)
            else:
                try:
                    temp_path = await download_file_async(source)
                    file_path = temp_path
                except ValueError as e:
                    raise ValueError(str(e))
        
        if base_loader is None:
            if is_file_path(file_path):
                ext = get_file_extension(file_path)
                if ext not in LOADER_MAPPING:
                    raise ValueError(f"No loader available for file extension: {ext}")
                base_loader = LOADER_MAPPING[ext](file_path)
                loader_type = type(base_loader).__name__
            else:
                if not source or not isinstance(source, str):
                    raise ValueError("Raw text source must be a non-empty string")
                base_loader = RawTextLoader(source)
                loader_type = "RawTextLoader"
        
        chunked_loader = ChunkedLoader(
            base_loader,
            source if is_url(source) else "raw text",
            chunk_size,
            chunk_overlap,
            debug,
            max_source_length
        )
        
        return chunked_loader, temp_path, loader_type
        
    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except:
                pass
        if isinstance(e, ValueError):
            raise
        else:
            raise ValueError(f"Error creating document loader for {source}: {str(e)}")

