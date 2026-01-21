"""
Document Ingestion Module
Handles loading and processing of various document types including:
- Text documents (PDF, DOCX, TXT)
- Tables (CSV, XLSX)
- Images (PNG, JPG, JPEG)
"""
import os
import base64
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
from PIL import Image
import io

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)

from app.config import settings


class DocumentIngestion:
    """
    Handles document ingestion for various file types.
    Supports text, tables, and images with appropriate processing.
    """
    
    def __init__(self):
        # Document-type specific text splitters
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size_text,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.table_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size_table,
            chunk_overlap=50,  # Less overlap for structured data
            separators=["\n\n", "\n", " ", ""]
        )
        self.image_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size_image,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.supported_extensions = {
            'text': ['.pdf', '.docx', '.txt', '.md'],
            'table': ['.csv', '.xlsx', '.xls'],
            'image': ['.png', '.jpg', '.jpeg', '.gif', '.bmp']
        }
    
    def get_file_type(self, file_path: str) -> str:
        """Determine the type of file based on extension"""
        ext = Path(file_path).suffix.lower()
        for file_type, extensions in self.supported_extensions.items():
            if ext in extensions:
                return file_type
        raise ValueError(f"Unsupported file type: {ext}")
    
    def load_text_document(self, file_path: str) -> List[Document]:
        """Load text-based documents (PDF, DOCX, TXT)"""
        ext = Path(file_path).suffix.lower()
        
        if ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif ext == '.docx':
            loader = Docx2txtLoader(file_path)
        elif ext in ['.txt', '.md']:
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            raise ValueError(f"Unsupported text file type: {ext}")
        
        documents = loader.load()
        
        # Add metadata
        for doc in documents:
            doc.metadata['source'] = file_path
            doc.metadata['file_type'] = 'text'
            doc.metadata['file_name'] = Path(file_path).name
        
        return documents
    
    def load_table_document(self, file_path: str) -> List[Document]:
        """Load table-based documents (CSV, XLSX) with row-based chunking for better retrieval"""
        ext = Path(file_path).suffix.lower()
        documents = []
        
        if ext == '.csv':
            df = pd.read_csv(file_path)
            documents.extend(self._dataframe_to_documents(df, file_path))
        elif ext in ['.xlsx', '.xls']:
            excel_file = pd.ExcelFile(file_path)
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                documents.extend(self._dataframe_to_documents(df, file_path, sheet_name))
        
        return documents
    
    def _dataframe_to_documents(self, df: pd.DataFrame, file_path: str,
                                sheet_name: Optional[str] = None) -> List[Document]:
        """Convert DataFrame to multiple documents - one per row for precise retrieval"""
        documents = []
        file_name = Path(file_path).name
        columns = list(df.columns)
        
        # Create a summary document
        summary = self._create_table_summary(df, file_path, sheet_name)
        documents.append(Document(
            page_content=summary,
            metadata={
                'source': file_path,
                'file_type': 'table',
                'file_name': file_name,
                'sheet_name': sheet_name or '',
                'is_summary': True,
                'rows': len(df),
                'columns': columns
            }
        ))
        
        # Create per-row documents for precise retrieval
        for idx, row in df.iterrows():
            row_text = self._row_to_text(row, columns, file_name)
            documents.append(Document(
                page_content=row_text,
                metadata={
                    'source': file_path,
                    'file_type': 'table',
                    'file_name': file_name,
                    'sheet_name': sheet_name or '',
                    'row_index': int(idx),
                    'columns': columns
                }
            ))
        
        return documents
    
    def _row_to_text(self, row: pd.Series, columns: List[str], file_name: str) -> str:
        """Convert a single row to searchable text"""
        parts = [f"From {file_name}:"]
        for col in columns:
            value = row[col]
            if pd.notna(value):
                parts.append(f"{col}: {value}")
        return " | ".join(parts)
    
    def _create_table_summary(self, df: pd.DataFrame, file_path: str,
                              sheet_name: Optional[str] = None) -> str:
        """Create a summary document for the table"""
        lines = []
        file_name = Path(file_path).name
        
        if sheet_name:
            lines.append(f"Table Summary: {file_name} - Sheet: {sheet_name}")
        else:
            lines.append(f"Table Summary: {file_name}")
        
        lines.append(f"Columns: {', '.join(df.columns.astype(str))}")
        lines.append(f"Total Rows: {len(df)}")
        
        # Add column statistics
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                lines.append(f"  - {col}: min={df[col].min()}, max={df[col].max()}, mean={df[col].mean():.2f}")
            else:
                unique_values = df[col].dropna().unique()
                if len(unique_values) <= 10:
                    lines.append(f"  - {col}: values include {', '.join(map(str, unique_values[:10]))}")
                else:
                    lines.append(f"  - {col}: {len(unique_values)} unique values")
        
        return "\n".join(lines)
    
    def load_image_document(self, file_path: str, 
                           vision_model: Optional[Any] = None) -> List[Document]:
        """
        Load image documents.
        If a vision model is provided, extract text/description from the image.
        Otherwise, try OCR or store image metadata.
        """
        image = Image.open(file_path)
        
        # Get image metadata
        metadata = {
            'source': file_path,
            'file_type': 'image',
            'file_name': Path(file_path).name,
            'width': image.width,
            'height': image.height,
            'format': image.format,
            'mode': image.mode
        }
        
        # Convert image to base64 for storage/processing
        buffered = io.BytesIO()
        image.save(buffered, format=image.format or 'PNG')
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        metadata['image_base64'] = img_base64[:100] + '...'  # Truncate for storage
        
        # Try to extract text content
        description = ""
        
        # Method 1: Try vision model if provided
        if vision_model:
            description = self._describe_image_with_vision(image, vision_model)
        
        # Method 2: Try Ollama's llava model for image understanding
        if not description or description.startswith("Image file"):
            description = self._describe_image_with_ollama(img_base64, file_path)
        
        # Method 3: Fallback to basic metadata description
        if not description:
            description = f"Image file: {Path(file_path).name}. Dimensions: {image.width}x{image.height}. Format: {image.format}"
        
        return [Document(
            page_content=description,
            metadata=metadata
        )]
    
    def _describe_image_with_ollama(self, img_base64: str, file_path: str) -> str:
        """Use Ollama's llava model to describe image content"""
        try:
            import httpx
            from app.config import settings
            
            # Try llava model for vision
            response = httpx.post(
                f"{settings.ollama_base_url}/api/generate",
                json={
                    "model": "llava:7b",
                    "prompt": "Describe this image in detail. Extract ALL text, numbers, labels, titles, and data you can see. List everything visible including headings, bullet points, and any structured information.",
                    "images": [img_base64],
                    "stream": False
                },
                timeout=180.0
            )
            
            if response.status_code == 200:
                result = response.json()
                description = result.get("response", "")
                if description:
                    return f"Image: {Path(file_path).name}\n\nContent extracted by vision model:\n{description}"
        except Exception as e:
            print(f"Ollama vision unavailable for {file_path}: {e}")
        
        return ""
    
    def _describe_image_with_vision(self, image: Image.Image, vision_model: Any) -> str:
        """Use a vision model to describe the image content"""
        try:
            # Convert image to base64
            buffered = io.BytesIO()
            image.save(buffered, format='PNG')
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            # Use the vision model to describe
            response = vision_model.invoke([
                {
                    "type": "text",
                    "text": "Describe this image in detail. Include any text, data, charts, or visual elements you can see."
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img_base64}"}
                }
            ])
            return response.content
        except Exception as e:
            return f"Image file (description unavailable: {str(e)})"
    
    def process_file(self, file_path: str, 
                    vision_model: Optional[Any] = None) -> List[Document]:
        """
        Process a single file and return chunked documents.
        
        Args:
            file_path: Path to the file to process
            vision_model: Optional vision model for image description
            
        Returns:
            List of Document objects with chunks
        """
        file_type = self.get_file_type(file_path)
        
        if file_type == 'text':
            documents = self.load_text_document(file_path)
            # Split text documents into chunks using text-specific splitter
            chunks = self.text_splitter.split_documents(documents)
            return chunks
        elif file_type == 'table':
            # Tables are already converted to row-based documents - no further chunking needed
            documents = self.load_table_document(file_path)
            # Only split very large summary documents
            chunks = []
            for doc in documents:
                if doc.metadata.get('is_summary') and len(doc.page_content) > settings.chunk_size_table * 2:
                    split_docs = self.table_splitter.split_documents([doc])
                    chunks.extend(split_docs)
                else:
                    chunks.append(doc)
            return chunks
        elif file_type == 'image':
            # Use image splitter for long descriptions
            documents = self.load_image_document(file_path, vision_model)
            chunks = []
            for doc in documents:
                if len(doc.page_content) > settings.chunk_size_image:
                    split_docs = self.image_splitter.split_documents([doc])
                    chunks.extend(split_docs)
                else:
                    chunks.append(doc)
            return chunks
        else:
            raise ValueError(f"Unknown file type: {file_type}")
    
    def process_directory(self, directory_path: str,
                         vision_model: Optional[Any] = None) -> List[Document]:
        """
        Process all supported files in a directory.
        
        Args:
            directory_path: Path to the directory to process
            vision_model: Optional vision model for image description
            
        Returns:
            List of all Document objects from all files
        """
        all_documents = []
        directory = Path(directory_path)
        
        # Get all supported extensions
        all_extensions = []
        for extensions in self.supported_extensions.values():
            all_extensions.extend(extensions)
        
        # Find all supported files
        for ext in all_extensions:
            for file_path in directory.glob(f"**/*{ext}"):
                try:
                    documents = self.process_file(str(file_path), vision_model)
                    all_documents.extend(documents)
                    print(f"Processed: {file_path.name} - {len(documents)} chunks")
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")
        
        return all_documents


# Singleton instance
document_ingestion = DocumentIngestion()
