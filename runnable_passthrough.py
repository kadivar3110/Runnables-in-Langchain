from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate 
from langchain_core.runnables import RunnableSequence,RunnableParallel , RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

## passthrough is usr to display output of the previuos chain 
## it just print the output of the previous chain without modifying it 

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template= "generate a joke about {topic} : ",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template= "now explain the following joke:\n{joke}\n: ",
    input_variables=['joke']
)

parser = StrOutputParser()
first_chain = RunnableSequence(prompt1, model, parser)

seco_chain = RunnableParallel({
    "joke" : RunnablePassthrough(),
    "explanation":RunnableSequence(prompt2, model, parser)
})

final_chain = RunnableSequence(first_chain, seco_chain)
result = final_chain.invoke({"topic" : "Cricket"})
print(result)