from openai import BaseModel


class ServerSettings(BaseModel):
    
    port: int
    allowed_origins : list[str]
    