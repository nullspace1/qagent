
import type {
    APIErrorDTO,
    ConfigRefreshResponseDTO,
    ConversationDTO,
    CreateSessionResponseDTO,
    DeleteSessionResponseDTO,
    Dependencies,
    HealthDTO,
    JsonValue,
    RefreshResponseDTO,
    ResendLastMessageResponseDTO,
    SendMessageResponseDTO,
    SessionDTO,
    SessionStateDTO,
    SessionsDTO,
} from "../dto";

export class QAgentAPIError extends Error {
    constructor(
        public readonly status: number,
        public readonly body: APIErrorDTO,
    ) {
        super(body.error);
        this.name = "QAgentAPIError";
    }
}

export class QAgentAPIService {
    
    private readonly baseUrl: string;

    constructor(url: string, port: number) {
        const host = /^https?:\/\//i.test(url) ? url : `http://${url}`;
        this.baseUrl = `${host.replace(/\/$/, "")}:${port}`;
    }

    private async request<T>(path: string, init?: RequestInit): Promise<T> {
        const response = await fetch(`${this.baseUrl}${path}`, init);
        const body = await response.json() as T | APIErrorDTO;

        if (!response.ok) {
            const error = body as APIErrorDTO;
            throw new QAgentAPIError(response.status, {
                ...error,
                error: error.error ?? `Request failed with status ${response.status}`,
            });
        }

        return body as T;
    }

    async health(): Promise<HealthDTO> {
        return this.request<HealthDTO>("/health");
    }

    async sessions(): Promise<SessionsDTO> {
        return this.request<SessionsDTO>("/session");
    }

    async sessions_status(): Promise<SessionsDTO> {
        return this.request<SessionsDTO>("/session/status");
    }

    async refresh_agent_settings(): Promise<RefreshResponseDTO> {
        return this.request<RefreshResponseDTO>("/sessions/agent_settings", {
            method: "PATCH",
        });
    }

    async create_session(
        dependencies: Dependencies,
    ): Promise<CreateSessionResponseDTO> {
        return this.request<CreateSessionResponseDTO>("/session", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(dependencies),
        });
    }

    async get_required_dependencies(): Promise<JsonValue> {
        return this.request<JsonValue>("/session/required_dependencies");
    }

    async get_session(session_id: string): Promise<SessionDTO> {
        return this.request<SessionDTO>(
            `/session/${encodeURIComponent(session_id)}`,
        );
    }

    async get_conversation(
        session_id: string,
        index = 0,
    ): Promise<ConversationDTO> {
        return this.request<ConversationDTO>(
            `/session/${encodeURIComponent(session_id)}/conversation?index=${encodeURIComponent(index)}`,
        );
    }

    async get_session_state(session_id: string): Promise<SessionStateDTO> {
        return this.request<SessionStateDTO>(
            `/session/${encodeURIComponent(session_id)}/state`,
        );
    }

    async refresh_config(): Promise<ConfigRefreshResponseDTO> {
        return this.request<ConfigRefreshResponseDTO>("/config/refresh");
    }

    async send_message(
        session_id: string,
        message: string,
    ): Promise<SendMessageResponseDTO> {
        return this.request<SendMessageResponseDTO>(
            `/session/${encodeURIComponent(session_id)}/conversation`,
            {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message }),
            },
        );
    }

    async resend_last_message(
        session_id: string,
    ): Promise<ResendLastMessageResponseDTO> {
        return this.request<ResendLastMessageResponseDTO>(
            `/session/${encodeURIComponent(session_id)}/conversation/unread`,
            { method: "POST" },
        );
    }

    async delete_session(session_id: string): Promise<DeleteSessionResponseDTO> {
        return this.request<DeleteSessionResponseDTO>(
            `/session/${encodeURIComponent(session_id)}`,
            { method: "DELETE" },
        );
    }
}
