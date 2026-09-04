

# pyright: reportUnusedFunction=false

from argparse import ArgumentParser
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from pydantic import ValidationError

from server.src.app import App
from server.src.default_file_writer import FileWriter
from server.src.dto import Dependencies, MessageRequest
from server.src.scanner import ClassScanner, ToolScanner
from fastapi.middleware.cors import CORSMiddleware


def build_app(folder_path: Path) -> App:
    class_scanner = ClassScanner()
    return App(
        folder_path,
        class_scanner=class_scanner,
        tool_scanner=ToolScanner(class_scanner=class_scanner),
        file_writer=FileWriter(),
    )

def create_instance(folder_path : Path) -> None:
    build_app(folder_path)

def launch_qagent_app(folder_path : Path) -> None:
    app = build_app(folder_path)
    
    origins = app.server_settings.allowed_origins
    
    if len(origins) == 0:
        origins = ["*"]
    
    api = FastAPI(
        title="QAgent API",
        description="API for QAgent",
        version="0.1.0",
    )
    
    api.add_middleware(
            CORSMiddleware,
            allow_origins=origins,            # Allows requests from these specific domains
            allow_credentials=True,           # Allows cookies and authentication headers
            allow_methods=["*"],              # Allows all HTTP methods (GET, POST, PUT, DELETE, etc.)
            allow_headers=["*"],              # Allows all HTTP headers
    )
    
    
    @api.get('/health', status_code=200)
    def health():
        return JSONResponse(content={"status": "OK"}, status_code=200)
    
    @api.get("/session/status", status_code=200)
    def get_sessions_status():
        return JSONResponse(
            content={
                "sessions_status": [
                    status.model_dump() for status in app.get_sessions_status()
                    ]},
            status_code=200,
        )
        
    @api.get("/session", status_code=200)
    def get_sessions():
        return JSONResponse(
            content={
                "sessions_status": [
                    status.model_dump() for status in app.get_sessions_status()
                    ]},
            status_code=200,
        )
        
    @api.patch(
        "/sessions/agent_settings",
        status_code=200,
        summary="Refresh session agent settings",
        description=(
            "Reload agent_settings.json and apply the settings to every valid "
            "existing session. Updated sessions are persisted immediately."
        ),
    )
    def refresh_agent_settings():
        app.refresh_sessions_agent_settings()
        return JSONResponse(content={"status": "OK"}, status_code=200)
    
    @api.post("/session", status_code=201)
    def create_session(dependencies: Dependencies):
        session = app.create_session(dependencies)
        if isinstance(session, ValidationError):
            return JSONResponse(content={"error": "Invalid dependencies", "details": session.errors()}, status_code=400)
        if isinstance(session, JsonSchemaValidationError):
            return JSONResponse(
                content={
                    "error": "Invalid dependencies",
                    "details": session.message,
                },
                status_code=400,
            )
        return JSONResponse(content={"session_id": session.id}, status_code=201)
    
    @api.get("/session/required_dependencies", status_code=200)
    def get_required_dependencies():
        return JSONResponse(content=app.get_required_dependencies(), status_code=200)
    
    @api.get("/session/{session_id}", status_code=200)
    def get_session(session_id: str):
        session = app.get_session(session_id)
        if session == "Session does not exist":
            return JSONResponse(content={"error": "Session does not exist"}, status_code=404)
        if isinstance(session, ValidationError):
            return JSONResponse(content={"error": "Session is invalid", "details": session.errors()}, status_code=400)
        if isinstance(session, JsonSchemaValidationError):
            return JSONResponse(
                content={"error": "Session is invalid", "details": session.message},
                status_code=400,
            )
        return JSONResponse(
            content=session.model_dump(mode="json"),
            status_code=200,
        )
    
    @api.get("/session/{session_id}/conversation", status_code=200)
    def get_conversation(session_id: str, index : int = 0):
        result = app.get_session_messages(session_id, index)
        if isinstance(result, ValidationError):
            return JSONResponse(content={"error": "Session is invalid", "details": result.errors()}, status_code=400)
        if isinstance(result, JsonSchemaValidationError):
            return JSONResponse(
                content={"error": "Session is invalid", "details": result.message},
                status_code=400,
            )
        messages, new_index = result
        return JSONResponse(content={
            "messages": [
                message.model_dump(mode="json") for message in messages
            ],
            "index": new_index
        }, status_code=200)
        
    @api.get(
        "/session/{session_id}/state",
        status_code=200,
        summary="Get session state",
        description="Return the current processing state of a session.",
    )
    def get_session_state(session_id: str):
        return JSONResponse(content={
            "state": app.get_session_state(session_id)
            }, status_code=200)
     
    @api.get("/config/refresh", status_code=200)
    def refresh_config():
        try:
            app.refresh()
        except Exception as e:
            return JSONResponse(content={"error": str(e)}, status_code=500)
        return JSONResponse(content={"message": "Config refreshed"}, status_code=200)
     
    @api.post("/session/{session_id}/conversation", status_code=200)
    def send_message(session_id: str,message_request: MessageRequest):
        result = app.send_message(session_id, message_request.message)
        if result == 'Session does not exist':
            return JSONResponse(content={"error": "Session does not exist"}, status_code=404)
        if result == 'Session is in use':
            return JSONResponse(content={"error": "Session is active"}, status_code=409)
        if isinstance(result, ValidationError):
            return JSONResponse(
                content={"error": "Session is invalid", "details": result.errors()},
                status_code=400,
            )
        if isinstance(result, JsonSchemaValidationError):
            return JSONResponse(
                content={"error": "Session is invalid", "details": result.message},
                status_code=400,
            )
        return JSONResponse(content={"response": "Message sent"}, status_code=200)
    
    @api.post("/session/{session_id}/conversation/unread", status_code=200)
    def resend_last_message(session_id: str):
        result = app.resend_last_message(session_id)
        if result == 'Session does not exist':
            return JSONResponse(content={"error": "Session does not exist"}, status_code=404)
        if result == 'Session is in use':
            return JSONResponse(content={"error": "Session is active"}, status_code=409)
        if isinstance(result, ValidationError):
            return JSONResponse(
                content={"error": "Session is invalid", "details": result.errors()},
                status_code=400,
            )
        if isinstance(result, JsonSchemaValidationError):
            return JSONResponse(
                content={"error": "Session is invalid", "details": result.message},
                status_code=400,
            )
        return JSONResponse(content={"response": "Last message resent"}, status_code=200)

    
    @api.delete("/session/{session_id}", status_code=200)
    async def delete_session(session_id: str):
        response = await app.delete_session(session_id)
        if response == 'Session does not exist':
            return JSONResponse(content={"error": "Session does not exist"}, status_code=404)
        if response == 'Session is in use':
            return JSONResponse(content={"error": "Session is active"}, status_code=409)
        return JSONResponse(content={"response": response}, status_code=200)
    
    import uvicorn
    uvicorn.run(api, host="0.0.0.0", port=app.server_settings.port)

def main() -> None:
    
    argparser = ArgumentParser(
        prog='QAgent',
        description='QAgent CLI',
        epilog='QAgent CLI'
    )
    
    argparser.add_argument(
        '-p',
        '--path',
        help='Path to the QAgent folder',
        required=True
    )
    
    argparser.add_argument(
        '-c',
        '--create-only',
        help='Create a new QAgent instance',
        action='store_true'
    )
    
    args = argparser.parse_args()
    
    path = Path(args.path)
    parsed_path = path.resolve()
    parsed_path.mkdir(parents=True, exist_ok=True)
    
    if args.create_only:
        create_instance(parsed_path)
        return
    
    launch_qagent_app(parsed_path)
    
    
if __name__ == "__main__":
    main()
