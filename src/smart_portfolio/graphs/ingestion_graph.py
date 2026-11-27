
import logging
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Structured extraction schemas
# --------------------------------------------------

class Experience(BaseModel):
    company: str
    role: Optional[str] = None
    description: Optional[str] = None


class Project(BaseModel):
    name: str
    description: Optional[str] = None
    technologies: list[str] = Field(default_factory=list)


class Education(BaseModel):
    institution: str
    degree: Optional[str] = None
    field_of_study: Optional[str] = None


class PortfolioExtraction(BaseModel):
    person_name: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    experiences: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)


# --------------------------------------------------
# Ingestion graph state
# --------------------------------------------------

class IngestionState(TypedDict, total=False):
    text: str
    filename: str
    source_id: str
    version_id: str

    extracted_data: dict
    graph_stored: bool


# --------------------------------------------------
# Node 1: Extract entities and relationships
# --------------------------------------------------

def extract_entities(state: IngestionState, llm):

    logger.info(
        "[INGESTION GRAPH] Extracting entities from %s",
        state["filename"],
    )

    structured_llm = llm.with_structured_output(
        PortfolioExtraction
    )

    prompt = f"""
    Extract professional portfolio information from the
    following document.

    Extract only information explicitly supported by the document.

    Identify:
    1. Person's full name
    2. Technical and professional skills
    3. Employment experiences, companies and roles
    4. Projects and technologies used in each project
    5. Educational qualifications and institutions

    Rules:
    - Do not invent missing information.
    - Do not infer that a person worked at a company just
      because the company name appears in another context.
    - Only associate technologies with a project when the
      document explicitly supports that association.
    - Preserve actual names as written in the document.
    - Use empty lists when information is unavailable.
    - If the document does not identify a person, return
      null for person_name.

    DOCUMENT:
    {state["text"]}
    """

    result = structured_llm.invoke(prompt)

    extracted_data = result.model_dump()

    logger.info(
        "[INGESTION GRAPH] Extraction completed | "
        "Person: %s | Skills: %s | Experiences: %s | Projects: %s",
        extracted_data.get("person_name"),
        len(extracted_data.get("skills", [])),
        len(extracted_data.get("experiences", [])),
        len(extracted_data.get("projects", [])),
    )

    return {"extracted_data": extracted_data}


# --------------------------------------------------
# Node 2: Store entities and relationships in Neo4j
# --------------------------------------------------

def store_graph(state: IngestionState, neo4j_connection):

    data = state["extracted_data"]

    person_name = data.get("person_name")

    if not person_name or not person_name.strip():
        raise ValueError(
            "Could not identify the person's name in the document. "
            "Neo4j ingestion was not performed."
        )

    person_name = person_name.strip()

    parameters = {
        "person_name": person_name,
        "person_key": person_name.casefold(),
        "source_id": state["source_id"],
        "version_id": state["version_id"],
        "filename": state["filename"],
        "skills": [
            item.strip()
            for item in data.get("skills", [])
            if item and item.strip()
        ],
        "experiences": [
            item for item in data.get("experiences", [])
            if item.get("company")
        ],
        "projects": [
            item for item in data.get("projects", [])
            if item.get("name")
        ],
        "education": [
            item for item in data.get("education", [])
            if item.get("institution")
        ],
    }

    driver = neo4j_connection.driver
    database = neo4j_connection.database

    def write_graph(tx, params):

        # 1. Create/reuse Person and Document nodes.
        tx.run(
            """
            MERGE (p:Person {person_key: $person_key})
            SET p.name = $person_name

            MERGE (d:Document {source_id: $source_id})
            SET d.filename = $filename,
                d.version_id = $version_id

            MERGE (p)-[r:HAS_DOCUMENT {
                source_id: $source_id,
                version_id: $version_id
            }]->(d)
            """,
            **params,
        ).consume()

        # 2. Store skills.
        tx.run(
            """
            MATCH (p:Person {person_key: $person_key})

            UNWIND $skills AS skill_name

            MERGE (s:Skill {name_key: toLower(skill_name)})
            SET s.name = skill_name

            MERGE (p)-[r:HAS_SKILL {
                source_id: $source_id,
                version_id: $version_id
            }]->(s)
            """,
            **params,
        ).consume()

        # 3. Store companies and employment relationships.
        tx.run(
            """
            MATCH (p:Person {person_key: $person_key})

            UNWIND $experiences AS experience

            MERGE (c:Company {
                name_key: toLower(experience.company)
            })
            SET c.name = experience.company

            MERGE (p)-[r:WORKED_AT {
                source_id: $source_id,
                version_id: $version_id,
                company_key: toLower(experience.company)
            }]->(c)

            SET r.role = experience.role,
                r.description = experience.description
            """,
            **params,
        ).consume()

        # 4. Store projects and their technologies.
        tx.run(
            """
            MATCH (p:Person {person_key: $person_key})

            UNWIND $projects AS project

            MERGE (pr:Project {
                name_key: toLower(project.name)
            })
            SET pr.name = project.name,
                pr.description = project.description

            MERGE (p)-[r:DEVELOPED {
                source_id: $source_id,
                version_id: $version_id,
                project_key: toLower(project.name)
            }]->(pr)

            WITH pr, project,
                 $source_id AS source_id,
                 $version_id AS version_id

            UNWIND project.technologies AS technology_name

            MERGE (t:Technology {
                name_key: toLower(technology_name)
            })
            SET t.name = technology_name

            MERGE (pr)-[u:USES {
                source_id: source_id,
                version_id: version_id
            }]->(t)
            """,
            **params,
        ).consume()

        # 5. Store education.
        tx.run(
            """
            MATCH (p:Person {person_key: $person_key})

            UNWIND $education AS education

            MERGE (e:Institution {
                name_key: toLower(education.institution)
            })
            SET e.name = education.institution

            MERGE (p)-[r:STUDIED_AT {
                source_id: $source_id,
                version_id: $version_id,
                institution_key: toLower(education.institution)
            }]->(e)

            SET r.degree = education.degree,
                r.field_of_study = education.field_of_study
            """,
            **params,
        ).consume()

        # 6. Remove old relationships for this source only.
        # The new version has already been created in this transaction.
        tx.run(
            """
            MATCH ()-[r {source_id: $source_id}]->()
            WHERE r.version_id <> $version_id
            DELETE r
            """,
            source_id=params["source_id"],
            version_id=params["version_id"],
        ).consume()

    # All Neo4j writes and version cleanup are transactional.
    with driver.session(database=database) as session:
        session.execute_write(write_graph, parameters)

    logger.info(
        "[INGESTION GRAPH] Neo4j storage completed | "
        "Source: %s | Version: %s",
        state["source_id"],
        state["version_id"],
    )

    return {"graph_stored": True}


# --------------------------------------------------
# Build ingestion graph
# --------------------------------------------------

def create_ingestion_graph(llm, neo4j_connection):

    builder = StateGraph(IngestionState)

    builder.add_node(
        "extract_entities",
        lambda state: extract_entities(state, llm),
    )

    builder.add_node(
        "store_graph",
        lambda state: store_graph(state, neo4j_connection),
    )

    builder.add_edge(START, "extract_entities")
    builder.add_edge("extract_entities", "store_graph")
    builder.add_edge("store_graph", END)

    ingestion_graph = builder.compile()

    logger.info("[INGESTION GRAPH] Graph compiled successfully")

    return ingestion_graph
