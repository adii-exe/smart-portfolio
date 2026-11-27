import os
from dotenv import load_dotenv


from neo4j import GraphDatabase

load_dotenv()

class Neo4jConnection:

    def __init__(self):
        self.driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI"),
            auth=(
                os.getenv("NEO4J_USERNAME"),
                os.getenv("NEO4J_PASSWORD"),
            ),
        )

        self.database = os.getenv("NEO4J_DATABASE", "neo4j")

    def close(self):
        self.driver.close()


neo4j_connection = Neo4jConnection()