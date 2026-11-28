from operator import not_

from pydantic import BaseModel, Field


class FilterMeta(BaseModel):
    keywords: list[str] = Field(
        default=[],
        exclude_if=not_,
        description=(
            "3-8 salient domain terms or named concepts as written in the "
            "text, each a word or a noun phrase of at most 3 words (e.g. "
            "['Garantiezeit', 'Lieferdatum']), excluding names already captured "
            "as entities. Give abbreviations in both forms (e.g. ['AGB', "
            "'Allgemeine Geschäftsbedingungen']). Never full sentences. Empty "
            "list if none stand out."
        ),
    )
    dates: list[str] = Field(
        default=[],
        exclude_if=not_,
        description=(
            "Every distinct date the chunk refers to, as ISO YYYY-MM-DD (e.g. "
            "['2023-04-01', '2024-12-31']). Empty list if no date is clear."
        ),
    )
    ent_persons: list[str] = Field(
        default=[],
        exclude_if=not_,
        description=(
            "People named in the chunk, each by the fullest name it gives, "
            "never a short or inflected form (e.g. ['Angela Merkel'], not "
            "['Merkel', 'Frau Merkel']), so a person reads the same in every "
            "chunk. Empty list if none."
        ),
    )
    ent_organizations: list[str] = Field(
        default=[],
        exclude_if=not_,
        description=(
            "Companies, agencies and institutions named in the chunk, each by "
            "the fullest name it gives and without a leading article (e.g. "
            "['Siemens AG'], not ['Siemens'] or ['Die Siemens AG']), so an "
            "organization reads the same in every chunk. Empty list if none."
        ),
    )
    ent_products: list[str] = Field(
        default=[],
        exclude_if=not_,
        description=(
            "Named products, software and brands in the chunk, not generic "
            "terms (e.g. not ['Smartphone']), each by the fullest name it gives, "
            "with version or model (e.g. ['Windows 11'], not ['Windows']), so a "
            "product reads the same in every chunk. Empty list if none."
        ),
    )
    ent_locations: list[str] = Field(
        default=[],
        exclude_if=not_,
        description=(
            "Countries, cities and regions named in the chunk, in their base "
            "form (e.g. ['Bayern'], not ['Bayerns']). Empty list if none."
        ),
    )


class EnrichedMeta(FilterMeta):
    context: str = Field(
        default="",
        description=(
            "2-3 full sentences that place the chunk in the document and state "
            "its key point: name what it is about from the document metadata, "
            "then summarize what it says (e.g. 'The warranty section of the "
            "Product X manual grants 24 months from delivery, wearing parts "
            "excluded.'). Never just repeat the title, and do not open with "
            "'This chunk' or 'This section'."
        ),
    )
    hypothetical_questions: list[str] = Field(
        default=[],
        description=(
            "2-3 distinct questions a user would naturally ask that the chunk "
            "answers directly (e.g. ['Wie lange gilt die Garantie auf Produkt "
            "X?']). Empty list if it answers none."
        ),
    )


ENTITY_FIELDS = tuple(
    field for field in FilterMeta.model_fields
    if field.startswith("ent_")
)
