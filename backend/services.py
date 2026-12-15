"""Dependency container: one place that builds and wires every backend component."""
from __future__ import annotations

from config import DB_PATH, Settings, settings_from_dict, setup_logging
from database.db_manager import Database
from .citation_manager import CitationManager
from .evidence_verifier import EvidenceVerifier
from .hybrid_retriever import HybridRetriever
from .llm_generator import LLMGenerator
from .metadata_manager import MetadataManager
from .gap_discovery import GapDiscovery
from .multimodal_processor import MultimodalProcessor
from .paper_comparator import PaperComparator
from .qa_pipeline import QAPipeline
from .research_analyzer import ResearchAnalyzer


class AppContext:
    def __init__(self, db_path=None, settings: Settings | None = None, use_nli: bool = True):
        setup_logging()
        self.db = Database(db_path or DB_PATH)
        self.settings = settings or settings_from_dict(self.db.get_settings())
        self.use_nli = use_nli
        self._build()

    def _build(self) -> None:
        s = self.settings
        self.retriever = HybridRetriever(self.db, s)
        self.generator = LLMGenerator(s, self.retriever.embedder, self.retriever.reranker)
        self.verifier = EvidenceVerifier(self.retriever, s, self.retriever.embedder, use_nli=self.use_nli)
        self.citations = CitationManager(self.db)
        self.ingestor = MetadataManager(self.db, s)
        self.analyzer = ResearchAnalyzer(self.retriever, self.generator, self.verifier, s)
        self.comparator = PaperComparator(self.analyzer)
        self.gaps = GapDiscovery(self.analyzer, self.comparator, self.retriever.embedder, self.generator)
        self.visuals = MultimodalProcessor(self.db, self.retriever, self.generator)
        self.qa = QAPipeline(self.db, s, self.retriever, self.generator, self.verifier, self.citations)

    def update_settings(self, new: dict) -> None:
        """Persist settings and rebuild components (models are cached globally so this is cheap)."""
        self.db.set_settings(new)
        self.settings = settings_from_dict({**self.db.get_settings()})
        self._build()
