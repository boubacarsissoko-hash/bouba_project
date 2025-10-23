import dataiku
from dataiku.llm.agent_tools import BaseAgentTool
import duckdb

class TopStationsText2SQLTool(BaseAgentTool):
    """Text2SQL tool for bike_trip_route_prepared_scored_clustered dataset
    Handles top N aggregations by Day_type using CTEs and ROW_NUMBER.
    """

    def __init__(self):
        self.dataset_name = "bike_trip_route_prepared_scored_clustered"
        self.dataset = dataiku.Dataset(self.dataset_name)
        self.llm_id = "openai:OpenAI:gpt-5"

        # Obtenir le schéma pour guider le LLM
        self.schema = [col["name"] for col in self.dataset.read_schema()]

    def get_descriptor(self, tool):
        return {
            "description": (
                "This tool converts natural language questions about bike trips into SQL queries, "
                "executes them, and returns the results in plain English. "
                "It can handle aggregations, CTEs (WITH), UNION ALL, COUNT, ROW_NUMBER, and top N queries."
            ),
            "inputSchema": {
                "$id": "TopStationsText2SQL",
                "title": "Text2SQL for bike trips top N",
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }

    def invoke(self, input, trace):
        nl_query = input["input"]["query"]

        # Étape 1 : Génération du SQL par LLM
        sql_prompt = f"""
        You are a Text2SQL assistant.
        Dataset: {self.dataset_name}
        Columns: {', '.join(self.schema)}

        Convert the following natural language question into a valid SQL query.
        The query should include possible CTEs (WITH), UNION ALL, COUNT, ROW_NUMBER, and top N logic.

        Question: "{nl_query}"
        Only output the SQL, no explanation.
        """

        client = dataiku.api_client()
        project = client.get_default_project()
        llm = project.get_llm(self.llm_id).as_langchain_chat_model()
        resp = llm.invoke(sql_prompt)
        sql = resp.content.strip().replace("```sql", "").replace("```", "").strip()

        # Étape 2 : Exécution SQL avec DuckDB
        try:
            df = self.dataset.get_dataframe()
            duckdb.register(self.dataset_name, df)
            result = duckdb.sql(sql).to_df()

            # Préparer un résumé du résultat
            if result.shape[0] == 1 and result.shape[1] == 1:
                result_summary = str(result.iloc[0, 0])
            else:
                result_summary = result.head(10).to_dict(orient="records")  # Limité à 10 lignes

            # Étape 3 : Reformuler en langage naturel
            answer_prompt = f"""
            You are an assistant that explains SQL query results in plain language.

            User question: "{nl_query}"
            SQL executed: {sql}
            SQL result: {result_summary}

            Provide a concise, clear answer in natural language.
            """
            answer_resp = llm.invoke(answer_prompt)
            answer = answer_resp.content.strip()

        except Exception as e:
            answer = f"Error executing SQL: {str(e)}"

        return {
            "output": answer,
            "sources": [{"type": "sql", "content": sql}]
        }
