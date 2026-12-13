import operator
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field

# Adzuna jin countries ko support karta hai
Country = Literal["at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
                  "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za"]


class ClarityCheck(BaseModel):
    """LLM ka structured output: request clear hai ya nahi."""
    role: str = Field(description="Best understanding of the job role, e.g. 'Data Analyst'")
    location: str = Field(description="Best understanding of the location, e.g. 'Bangalore, India'")
    is_clear: bool = Field(description="True only if role AND location are specific enough to search jobs")
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short clarifying questions. Empty if is_clear is true.",
    )


class SearchPlan(BaseModel):
    """Jobs API search plan."""
    title_variants: list[str] = Field(description="2-4 job title variants to search, e.g. ['data analyst', 'business analyst']")
    where: str = Field(description="Location string for the API, e.g. 'Bangalore' or 'Houston, Texas'")
    country: Country = Field(description="Adzuna 2-letter country code for the location")
    max_days_old: int = Field(default=30, description="Only postings newer than this many days")
    target_postings: int = Field(default=100, description="Roughly how many postings we want")


class BatchInput(TypedDict):
    """Send API ke zariye har parallel extract_skills node ko yahi input milta hai."""
    batch: list[dict]
    batch_no: int
    total: int


class ScoutState(TypedDict, total=False):
    request: str                                          # user ka raw input
    role: str
    location: str
    is_clear: bool                                        # routing decision 1 ka input
    clarifying_questions: list[str]
    clarifications: Annotated[list[dict], operator.add]   # {question, answer}
    clarify_rounds: int                                   # infinite loop se bachne ke liye
    review_plan: bool                                     # optional second HITL pause
    plan: dict                                            # SearchPlan as dict
    postings: list[dict]                                  # deduped + relevant postings
    analysis: dict                                        # demand, salary, skills (Python se computed)
    skill_results: Annotated[list[dict], operator.add]    # parallel batches ke results yahan jud jaate hain
    brief: dict                                           # final MarketBrief as dict
    fetch_attempts: int                                   # routing decision 2 ka input
    run_notes: Annotated[list[str], operator.add]         # brief ke "Run notes" ke liye