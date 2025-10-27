from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_ollama import ChatOllama

from schemas import AgentResponse

tools = [TavilySearch()]

llm = ChatOpenAI(model="gpt-4o-mini")
#llm = ChatOllama(model="llama3.1:latest")

agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse,
)


def main():
    print("Hello from search-agent!")
    print("Hello Chandan")
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "search for 3 job postings for an ai engineer using langchain in Bengaluru India on linkedin and list their details",
                }
            ]
        }
    )
    # Access structured response from the agent
    structured = result.get("structured_response", None)
    print(structured if structured is not None else result)


if __name__ == "__main__":
    main()
