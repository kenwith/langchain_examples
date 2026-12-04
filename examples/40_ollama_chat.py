"""Example: Using Ollama with LangChain's init_chat_model.

To run this example:

1. Install Ollama from https://ollama.com/ and start the server.
2. Pull a model, e.g. `ollama pull llama3.1`.
3. Run this script.

The script uses LangChain's `init_chat_model` function with the Ollama provider
to create a chat model and send a prompt.
"""

from langchain.chat_models import init_chat_model

llm = init_chat_model("llama3.1", model_provider="ollama")
response = llm.invoke("Hello, how are you?")
print(response.content)
