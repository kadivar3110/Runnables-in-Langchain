from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate 
from langchain_core.runnables import RunnableSequence,RunnableParallel , RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

## just convert a python function into a runnable 
# component so it can connect with other runnale components

def count_length(text):
    return len(text.split())

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template= "generate a joke about {topic} : ",
    input_variables=['topic']
)

parser = StrOutputParser()
first_chain = RunnableSequence(prompt1, model, parser)

seco_chain = RunnableParallel({
    "joke" : RunnablePassthrough(),
    "len_of_joke":RunnableLambda(count_length)
})

final_chain = RunnableSequence(first_chain, seco_chain)
result = final_chain.invoke({"topic":"cricket"})

print("joke :\n\n", result['joke'])
print("\nlength of joke : ", result['len_of_joke'])
