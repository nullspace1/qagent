from openai import BaseModel


class ServerSettings(BaseModel):
    
    port: int
    