"""
╔══════════════════════════════════════════════════════════════╗
║  VisionAI Pro - Product Database Manager                    ║
║  Manage product templates, metadata, and quick lookup       ║
╚══════════════════════════════════════════════════════════════╝
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from loguru import logger
from dataclasses import dataclass, field, asdict
import time


@dataclass
class ProductEntry:
    """A product in the database."""
    name: str
    category: str = "unknown"
    description: str = ""
    barcode: str = ""
    price: float = 0.0
    image_paths: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


class ProductDatabase:
    """
    Manages a database of known products with their templates
    and metadata for identification.
    """

    def __init__(self, db_path: str = "data/products.json"):
        self.db_path = Path(db_path)
        self.products: Dict[str, ProductEntry] = {}
        self._templates: Dict[str, List[np.ndarray]] = {}
        self._load_database()

    def _load_database(self):
        """Load product database from JSON file."""
        if self.db_path.exists():
            try:
                with open(self.db_path, "r") as f:
                    data = json.load(f)

                for name, entry_data in data.items():
                    self.products[name] = ProductEntry(**entry_data)

                    # Load template images
                    templates = []
                    for img_path in entry_data.get("image_paths", []):
                        if Path(img_path).exists():
                            img = cv2.imread(img_path)
                            if img is not None:
                                templates.append(img)
                    self._templates[name] = templates

                logger.info(f"Loaded {len(self.products)} products from database")
            except Exception as e:
                logger.error(f"Failed to load product database: {e}")
        else:
            logger.info("No existing product database found. Starting fresh.")
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def save(self):
        """Save product database to JSON file."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        data = {name: entry.to_dict() for name, entry in self.products.items()}

        with open(self.db_path, "w") as f:
            json.dump(data, f, indent=2, default=str)

        logger.info(f"Saved {len(self.products)} products to database")

    def add_product(
        self,
        name: str,
        category: str = "unknown",
        description: str = "",
        templates: List[np.ndarray] = None,
        save_templates: bool = True,
        **kwargs,
    ) -> ProductEntry:
        """Add a new product to the database."""
        image_paths = []

        if templates and save_templates:
            template_dir = self.db_path.parent / "templates" / name.replace(" ", "_")
            template_dir.mkdir(parents=True, exist_ok=True)

            for i, tmpl in enumerate(templates):
                path = str(template_dir / f"template_{i}.jpg")
                cv2.imwrite(path, tmpl)
                image_paths.append(path)

        entry = ProductEntry(
            name=name,
            category=category,
            description=description,
            image_paths=image_paths,
            **kwargs,
        )

        self.products[name] = entry
        self._templates[name] = templates or []

        self.save()
        logger.info(f"Product added: {name} (category: {category})")
        return entry

    def remove_product(self, name: str) -> bool:
        """Remove a product from the database."""
        if name in self.products:
            del self.products[name]
            self._templates.pop(name, None)
            self.save()
            logger.info(f"Product removed: {name}")
            return True
        return False

    def get_product(self, name: str) -> Optional[ProductEntry]:
        """Get product entry by name."""
        return self.products.get(name)

    def get_templates(self, name: str) -> List[np.ndarray]:
        """Get template images for a product."""
        return self._templates.get(name, [])

    def search(self, query: str) -> List[ProductEntry]:
        """Search products by name or category."""
        query_lower = query.lower()
        results = []
        for entry in self.products.values():
            if (
                query_lower in entry.name.lower()
                or query_lower in entry.category.lower()
                or query_lower in entry.description.lower()
            ):
                results.append(entry)
        return results

    def list_categories(self) -> List[str]:
        """Get all unique categories."""
        return list(set(p.category for p in self.products.values()))

    def capture_product_template(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        name: str,
    ) -> np.ndarray:
        """Capture a product template from a frame using bounding box."""
        x1, y1, x2, y2 = bbox
        template = frame[y1:y2, x1:x2].copy()

        if name in self._templates:
            self._templates[name].append(template)
        else:
            self._templates[name] = [template]

        return template

    @property
    def count(self) -> int:
        return len(self.products)

    def __len__(self) -> int:
        return len(self.products)

    def __contains__(self, name: str) -> bool:
        return name in self.products
