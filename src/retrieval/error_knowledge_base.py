"""
Error knowledge base for MCNP5 error diagnosis.
"""
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Union

from loguru import logger

from src.utils.config import settings


@dataclass
class ErrorRecord:
    """A record of an MCNP5 error."""
    error_type: str  # syntax, geometry, material, source
    error_pattern: str  # regex pattern to match error
    error_description: str  # human-readable description
    possible_causes: List[str]
    fix_suggestions: List[str]
    reference_sections: List[str]  # Related manual sections
    examples: List[str]  # Example error messages


class ErrorKnowledgeBase:
    """Knowledge base for MCNP5 error diagnosis."""

    def __init__(self, data_file: Optional[Path] = None):
        """
        Initialize the error knowledge base.

        Args:
            data_file: Path to JSON file with error records
        """
        if data_file is None:
            data_file = settings.error_db_dir / "error_records.json"

        self.data_file = data_file
        self.errors: List[ErrorRecord] = []

        if data_file.exists():
            self.load_from_file()
        else:
            self.initialize_default_errors()

    def initialize_default_errors(self) -> None:
        """Initialize with default MCNP5 error records."""
        self.errors = [
            # Syntax errors
            ErrorRecord(
                error_type="syntax",
                error_pattern=r"continuation\s+line\s+expected|line\s+too\s+long",
                error_description="Continuation line missing or line too long",
                possible_causes=[
                    "Missing '&' continuation character at end of line",
                    "Line exceeds 80 characters without continuation",
                ],
                fix_suggestions=[
                    "Add '&' at end of line to continue to next line",
                    "Break long lines into multiple lines with '&' continuation",
                    "Check for missing spaces before continuation character",
                ],
                reference_sections=["Input File Format", "Continuation Lines"],
                examples=[
                    "Error: continuation line expected after column 80",
                    "Error: line too long (120 characters)",
                ],
            ),
            ErrorRecord(
                error_type="syntax",
                error_pattern=r"undefined\s+surface\s+number",
                error_description="Undefined surface referenced in cell card",
                possible_causes=[
                    "Surface number not defined in surface cards",
                    "Typo in surface number reference",
                    "Surface defined after cell card that references it",
                ],
                fix_suggestions=[
                    "Define all surfaces before referencing them in cell cards",
                    "Check surface numbers for typos",
                    "Ensure surface definitions are in the correct section",
                ],
                reference_sections=["Surface Cards", "Cell Cards"],
                examples=[
                    "Error: undefined surface number 100 in cell 1",
                ],
            ),

            # Geometry errors
            ErrorRecord(
                error_type="geometry",
                error_pattern=r"surface\s+orientation\s+error|invalid\s+surface\s+combination",
                error_description="Surface orientation error or invalid combination",
                possible_causes=[
                    "Surface normal direction incorrect",
                    "Boolean operations (intersection/union) incorrectly specified",
                    "Inconsistent surface definitions",
                ],
                fix_suggestions=[
                    "Check surface normal directions (+/- signs)",
                    "Review Boolean logic in cell definitions",
                    "Use IMP card to visualize geometry",
                ],
                reference_sections=["Surface Orientation", "Boolean Operations"],
                examples=[
                    "Error: surface orientation error for surface 10",
                    "Error: invalid surface combination in cell 5",
                ],
            ),
            ErrorRecord(
                error_type="geometry",
                error_pattern=r"geometry\s+not\s+closed|infinite\s+geometry",
                error_description="Geometry not closed or infinite",
                possible_causes=[
                    "Missing surface definitions to enclose volume",
                    "Incorrect surface intersections leaving openings",
                    "Universe boundaries not properly defined",
                ],
                fix_suggestions=[
                    "Ensure all cells are bounded by surfaces",
                    "Check for gaps in geometry",
                    "Use FILL card properly for universes",
                ],
                reference_sections=["Geometry Specification", "Cell Definitions"],
                examples=[
                    "Error: geometry not closed for cell 3",
                    "Warning: infinite geometry detected",
                ],
            ),

            # Material errors
            ErrorRecord(
                error_type="material",
                error_pattern=r"material\s+not\s+defined|undefined\s+material",
                error_description="Material not defined for cell",
                possible_causes=[
                    "Missing material card",
                    "Material number referenced before definition",
                    "Typo in material number",
                ],
                fix_suggestions=[
                    "Add material card with appropriate composition",
                    "Define materials before referencing them in cell cards",
                    "Check material numbers for consistency",
                ],
                reference_sections=["Material Cards"],
                examples=[
                    "Error: material not defined for cell 2",
                    "Error: undefined material 100",
                ],
            ),
            ErrorRecord(
                error_type="material",
                error_pattern=r"invalid\s+material\s+composition|density\s+error",
                error_description="Invalid material composition or density",
                possible_causes=[
                    "Sum of atomic fractions not equal to 1.0",
                    "Negative or zero density",
                    "Invalid element or isotope specification",
                ],
                fix_suggestions=[
                    "Check that atomic fractions sum to 1.0",
                    "Verify density values are positive",
                    "Ensure element/isotope IDs are correct",
                ],
                reference_sections=["Material Composition", "Density Specification"],
                examples=[
                    "Error: invalid material composition for material 1",
                    "Error: density must be positive",
                ],
            ),

            # Source errors
            ErrorRecord(
                error_type="source",
                error_pattern=r"source\s+card\s+missing|no\s+source\s+defined",
                error_description="No source defined for problem",
                possible_causes=[
                    "Missing SDEF (source definition) card",
                    "Source defined in wrong section",
                    "All source particles killed before starting",
                ],
                fix_suggestions=[
                    "Add SDEF card with appropriate source parameters",
                    "Ensure source is defined in the correct location",
                    "Check for errors in cell/surface definitions that might kill source particles",
                ],
                reference_sections=["Source Definition"],
                examples=[
                    "Error: no source defined for problem",
                    "Warning: all source particles killed at birth",
                ],
            ),
            ErrorRecord(
                error_type="source",
                error_pattern=r"source\s+energy\s+range\s+error|invalid\s+source\s+distribution",
                error_description="Invalid source energy or distribution",
                possible_causes=[
                    "Energy range with minimum > maximum",
                    "Invalid probability distribution",
                    "Unphysical source parameters",
                ],
                fix_suggestions=[
                    "Check energy ranges (Emin < Emax)",
                    "Verify probability distributions sum to 1.0",
                    "Review source distribution parameters",
                ],
                reference_sections=["Source Energy Distributions"],
                examples=[
                    "Error: source energy range error (Emin > Emax)",
                    "Error: invalid source distribution type",
                ],
            ),
        ]

        logger.info(f"Initialized with {len(self.errors)} default error records")

    def add_error(self, error: ErrorRecord) -> None:
        """Add an error record to the knowledge base."""
        self.errors.append(error)

    def match_error(self, error_message: str) -> List[ErrorRecord]:
        """
        Match an error message against known error patterns.

        Args:
            error_message: The error message from MCNP5 output

        Returns:
            List of matching error records (sorted by match strength)
        """
        matches = []

        for error in self.errors:
            if re.search(error.error_pattern, error_message, re.IGNORECASE):
                matches.append(error)

        # Sort by specificity (longer patterns are more specific)
        matches.sort(key=lambda e: len(e.error_pattern), reverse=True)

        return matches

    def diagnose_error(self, error_message: str) -> Dict[str, any]:
        """
        Diagnose an error and provide suggestions.

        Args:
            error_message: The error message from MCNP5 output

        Returns:
            Dictionary with diagnosis results
        """
        matches = self.match_error(error_message)

        if not matches:
            return {
                "error_message": error_message,
                "matched": False,
                "diagnosis": "No matching error pattern found",
                "suggestions": ["Check MCNP5 manual for this error type"],
            }

        primary_match = matches[0]

        return {
            "error_message": error_message,
            "matched": True,
            "error_type": primary_match.error_type,
            "error_description": primary_match.error_description,
            "possible_causes": primary_match.possible_causes,
            "fix_suggestions": primary_match.fix_suggestions,
            "reference_sections": primary_match.reference_sections,
            "matching_pattern": primary_match.error_pattern,
            "all_matches": len(matches),
        }

    def save_to_file(self, file_path: Optional[Path] = None) -> None:
        """Save error records to JSON file."""
        if file_path is None:
            file_path = self.data_file

        # Ensure directory exists
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data = [asdict(error) for error in self.errors]

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(self.errors)} error records to {file_path}")

    def load_from_file(self, file_path: Optional[Path] = None) -> None:
        """Load error records from JSON file."""
        if file_path is None:
            file_path = self.data_file

        if not file_path.exists():
            logger.warning(f"Error data file not found: {file_path}")
            return

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.errors = [ErrorRecord(**item) for item in data]
            logger.info(f"Loaded {len(self.errors)} error records from {file_path}")
        except Exception as e:
            logger.error(f"Failed to load error records: {e}")
            self.errors = []

    def get_stats(self) -> Dict[str, any]:
        """Get statistics about the knowledge base."""
        type_counts = {}
        for error in self.errors:
            error_type = error.error_type
            type_counts[error_type] = type_counts.get(error_type, 0) + 1

        return {
            "total_errors": len(self.errors),
            "error_types": type_counts,
            "data_file": str(self.data_file),
        }

    def search_errors(
        self,
        query: str,
        error_type: Optional[str] = None,
    ) -> List[ErrorRecord]:
        """
        Search for errors by keyword.

        Args:
            query: Search query
            error_type: Filter by error type

        Returns:
            List of matching error records
        """
        query_lower = query.lower()
        results = []

        for error in self.errors:
            if error_type and error.error_type != error_type:
                continue

            # Search in description, causes, and suggestions
            search_text = (
                error.error_description.lower() +
                " " + " ".join(error.possible_causes).lower() +
                " " + " ".join(error.fix_suggestions).lower()
            )

            if query_lower in search_text:
                results.append(error)

        return results


def create_error_knowledge_base() -> ErrorKnowledgeBase:
    """Convenience function to create an error knowledge base."""
    return ErrorKnowledgeBase()


if __name__ == "__main__":
    # Test the error knowledge base
    ekb = create_error_knowledge_base()
    stats = ekb.get_stats()
    print(f"Error knowledge base stats: {stats}")

    # Test error matching
    test_errors = [
        "Error: continuation line expected after column 80",
        "Error: undefined surface number 100 in cell 1",
        "Error: material not defined for cell 2",
        "Unknown error: something went wrong",
    ]

    for error_msg in test_errors:
        print(f"\nDiagnosing: {error_msg}")
        diagnosis = ekb.diagnose_error(error_msg)
        if diagnosis["matched"]:
            print(f"  Type: {diagnosis['error_type']}")
            print(f"  Description: {diagnosis['error_description']}")
            print(f"  Suggestions: {diagnosis['fix_suggestions'][0]}")
        else:
            print("  No match found")