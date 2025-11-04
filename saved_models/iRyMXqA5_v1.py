import dataiku
import os
import subprocess
from dataiku.llm.python import BaseLLM
from dataikuapi.dss.llm import DSSLLMStreamedCompletionChunk, DSSLLMStreamedCompletionFooter

OPENAI_CONNECTION_NAME = "OpenAI"

class MyLLM(BaseLLM):
    def __init__(self):
        pass

    def process_stream(self, query, settings, trace):
        llm = dataiku.api_client().get_default_project().get_llm(f"openai:{OPENAI_CONNECTION_NAME}:gpt-5-mini")
        completion = llm.new_completion().with_message("The user wrote this. What do you think about this question?", "system")
        for message in query["messages"]:
            if message.get("content"):
                completion = completion.with_message(message["content"], message.get("role", "user"))
        completion.settings.update(settings)

        for chunk in completion.execute_streamed():
            if isinstance(chunk, DSSLLMStreamedCompletionChunk):
                yield {"chunk": {"text": chunk.text}}
            elif isinstance(chunk, DSSLLMStreamedCompletionFooter):
                yield {"footer": chunk.data}
    # 1. Définir le chemin vers votre script
project_home = os.environ["DIP_HOME"]
script_dir = f"{project_home}/lib/soccer_mcp/"
script_path = f"{script_dir}/soccer_server.py"

# 2. Simuler les variables d'environnement (votre clé API)
# C'est crucial pour le test !
my_env = os.environ.copy()
my_env["SOCCER_API_KEY"] = "6641729e39mshf73a52d46cb5d01p12d64ejsnf83b827c49c3"

# 3. Exécuter le script dans le bon dossier
# Le '!' exécute une commande shell

print(f"--- Démarrage du test dans le dossier : {script_dir} ---")

# Exécute la commande 'python soccer_server.py'
# en utilisant le 'cwd' et les variables d'environnement
process = subprocess.Popen(
    ["python", "soccer_server.py"],
    cwd=script_dir,
    env=my_env,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)

# 4. Afficher la sortie ou l'erreur
stdout, stderr = process.communicate()

print("--- Sortie Standard (stdout) ---")
print(stdout)

print("\n--- Sortie d'Erreur (stderr) ---")
print(stderr)