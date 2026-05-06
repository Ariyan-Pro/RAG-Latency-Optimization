# FastAPI Guide
FastAPI is a modern, fast web framework for building APIs with Python 3.7+.

## Key Features
- Fast: Very high performance
- Easy: Easy to use and learn
- Standards-based: Based on OpenAPI and JSON Schema

## Installation
`ash
pip install fastapi uvicorn
Basic Example
python
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"Hello": "World"}
`