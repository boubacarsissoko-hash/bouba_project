import dataiku
from dataiku.llm.agent_tools import BaseAgentTool
import duckdb

class Text2SQLBikeTripsTool(BaseAgentTool):
    """Text2SQL tool for bike_trip_route_prepared_scored_clustered dataset"""

    def __init__(self):
        self.dataset_name = "bike_trip_route_prepared_scored_clustered"
        self.dataset = dataiku.Dataset(self.dataset_name)

        # LLM à utiliser (configuré dans DSS)
        self.llm_id = "openai:OpenAI:gpt-4o"

        # Obtenir le schéma des colonnes du dataset
        self.schema = [col["name"] for col in self.dataset.read_schema()]

    def get_descriptor(self, tool):
        return {
            "description": (
                "This tool converts natural language questions about the bike_trip_route_prepared_scored_clustered dataset into SQL queries, executes them, and returns the results in plain English. "
                "It can handle aggregations, CTEs (WITH statements), UNION ALL, COUNT, and ROW_NUMBER operations."
            ),
            "inputSchema": {
                "$id": "Text2SQLBikeTrips",
                "title": "Text2SQL schema for bike trips",
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }

    def invoke(self, input, trace):
        nl_query = input["input"]["query"]

        # Step 1: Générer le SQL via le LLM
        sql_prompt = f"""
        You are a Text2SQL assistant.
        Dataset name: {self.dataset_name}
        Available columns: {', '.join(self.schema)}

        Convert the following natural language question into a valid SQL query with possible aggregations, CTEs (WITH), UNION ALL, COUNT, ROW_NUMBER, etc.
        Only output the SQL statement.

        Question: "{nl_query}"
        """

        client = dataiku.api_client()
        project = client.get_default_project()
        llm = project.get_llm(self.llm_id).as_langchain_chat_model()

        resp = llm.invoke(sql_prompt)
        sql = resp.content.strip()
        sql = sql.replace("```sql", "").replace("```", "").strip()

        # Step 2: Exécuter le SQL avec DuckDB
        try:
            df = self.dataset.get_dataframe()
            duckdb.register(self.dataset_name, df)
            result = duckdb.sql(sql).to_df()

            # Préparer un résumé pour le LLM
            if result.shape[0] == 1 and result.shape[1] == 1:
                result_summary = str(result.iloc[0,0])
            else:
                result_summary = result.head(10).to_dict(orient="records")  # On limite à 10 lignes pour résumé

            # Step 3: Reformuler le résultat en langage naturel
            answer_prompt = f"""
            You are an assistant that explains query results in natural language.

            User question: "{nl_query}"
            SQL executed: {sql}
            SQL result: {result_summary}

            Provide a clear and concise answer in plain English, tailored to the question.
            """

            answer_resp = llm.invoke(answer_prompt)
            answer = answer_resp.content.strip()

        except Exception as e:
            answer = f"Error executing SQL: {str(e)}"

        return {
            "output": answer,
            "sources": [{"type": "sql", "content": sql}]
        }
