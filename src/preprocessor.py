import re
import unicodedata
from typing import Dict, Any

class TextPreprocessor:
    def __init__(self, config: Dict[str, bool] = None):
        # Default options: all preprocessing steps enabled
        self.config = {
            "unicode_norm": True,
            "curly_quotes": True,
            "consistent_lines": True,
            "whitespace_norm": True,
            "header_footer_strip": True,
            "boilerplate_strip": True
        }
        if config:
            self.config.update(config)
            
    def normalize_unicode(self, text: str) -> str:
        """Normalizes unicode characters to NFC form."""
        return unicodedata.normalize("NFC", text)
        
    def replace_curly_quotes(self, text: str) -> str:
        """Replaces smart/curly quotes and dashes with straight equivalents."""
        replacements = {
            '\u201c': '"', '\u201d': '"',  # double quotes
            '\u2018': "'", '\u2019': "'",  # single quotes
            '\u2013': '-', '\u2014': '-',  # en dash, em dash
            '\u2026': '...'                # ellipsis
        }
        for orig, replacement in replacements.items():
            text = text.replace(orig, replacement)
        return text
        
    def normalize_line_endings(self, text: str) -> str:
        """Normalizes line endings to \n."""
        return text.replace("\r\n", "\n").replace("\r", "\n")
        
    def normalize_whitespace(self, text: str) -> str:
        """Collapses multiple spaces into single spaces and cleans empty lines."""
        # Collapse multiple horizontal spaces
        text = re.sub(r'[ \t]+', ' ', text)
        # Collapse multiple vertical newlines (max 2 consecutive newlines)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()
        
    def strip_headers_footers(self, text: str) -> str:
        """
        Strips repetitive headers/footers.
        Examples: Page numbers like 'Page 1 of 10' or common corporate header text.
        """
        # Page references like "Page 1 of 5" or "1 / 5"
        text = re.compile(r'(?i)^\s*(page\s+\d+(\s+of\s+\d+)?|\d+\s*/\s*\d+)\s*$', re.MULTILINE).sub('', text)
        # Corporate confidential or draft markings
        markings = [
            r'(?i)^\s*confidential\s*$',
            r'(?i)^\s*draft\s*$',
            r'(?i)^\s*internal\s+use\s+only\s*$'
        ]
        for pattern in markings:
            text = re.compile(pattern, re.MULTILINE).sub('', text)
        return text
        
    def strip_boilerplate(self, text: str) -> str:
        """Strips standard company copyrights or legal statements."""
        # Copyright notices
        text = re.compile(r'(?i)copyright\s+©\s+\d{4}.*all\s+rights\s+reserved\.?', re.MULTILINE).sub('', text)
        return text
        
    def preprocess(self, text: str) -> str:
        """Executes the preprocessing pipeline based on active configuration."""
        if not text:
            return ""
            
        if self.config.get("unicode_norm"):
            text = self.normalize_unicode(text)
            
        if self.config.get("curly_quotes"):
            text = self.replace_curly_quotes(text)
            
        if self.config.get("consistent_lines"):
            text = self.normalize_line_endings(text)
            
        if self.config.get("header_footer_strip"):
            text = self.strip_headers_footers(text)
            
        if self.config.get("boilerplate_strip"):
            text = self.strip_boilerplate(text)
            
        if self.config.get("whitespace_norm"):
            text = self.normalize_whitespace(text)
            
        return text
