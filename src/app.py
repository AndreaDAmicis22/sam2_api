import uvicorn
from fastapi import FastAPI, HTTPException
from pathlib import Path
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from algorithm import SAM_model
from models import InferRequest

TUTORIAL_NOTEBOOK_PATH: str = "src/tutorial.ipynb"

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = SAM_model()
    yield
    del app.state.model

app = FastAPI(title="SAM2 API", version="1.0.0", lifespan=lifespan)


@app.get("/")
async def root():
    return {"message": "SAM2 segmentation API running!"}


@app.get("/available-tasks")
async def available_tasks():
    return {"available-tasks": app.state.model.__class__.available_tasks()}


@app.get("/download-tutorial")
async def download_notebook():
    if not Path(TUTORIAL_NOTEBOOK_PATH).exists():
        return {"error": "Tutorial notebook file not found."}
    
    return FileResponse(
        path=TUTORIAL_NOTEBOOK_PATH,
        filename="tutorial.ipynb",
        media_type="application/x-ipynb+json"
    )


@app.post("/infer")
async def infer(req: InferRequest):
    print("Request received:", req.task)
    if req.task not in app.state.model.__class__.available_tasks():
        raise HTTPException(
            status_code=400,
            detail=f"Task '{req.task}' not supported. Available: {app.state.model.__class__.available_tasks()}"
        )
    try:
        result = app.state.model.infer(
            image_b64=req.image,
            task=req.task,
            points=req.points,
            labels=req.labels,
            box_coords=req.box_coords
        )
        print("Infer completed, returning result")
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}
    return {"result": result}



if __name__ == "__main__":
    uvicorn.run(
        "app:app",  
        host="0.0.0.0",      
        port=8002,
        reload=True
    )
