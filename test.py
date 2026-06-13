import os
from pydantic import BaseModel, Field
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint


class Movie(BaseModel):
    title: str = Field(description="Movie title")
    year: int = Field(description="Release year")

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
)

chat_model = ChatHuggingFace(llm=llm)

structured_model = chat_model.with_structured_output(Movie)

response = structured_model.invoke(
    "Provide details about Inception"
)

print(response)


# import os
# from langchain.chat_models import init_chat_model
# from pydantic import BaseModel, Field




# # 1. Define your schema
# class Movie(BaseModel):
#     """A movie with details."""
#     title: str = Field(description="The title of the movie")
#     year: int = Field(description="The year the movie was released")

# # 2. Instantiate your model
# llm = init_chat_model(
#     "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
#     model_provider="huggingface",
    
#     # temperature=0.7,
#     # max_tokens=1024,
# )

# # 3. Create a model with structured output enabled
# model_with_structure = llm.with_structured_output(Movie)

# # 4. Invoke it
# response = model_with_structure.invoke("Provide details about Inception")
# print(response) 
# # Output: Movie(title='Inception', year=2010)