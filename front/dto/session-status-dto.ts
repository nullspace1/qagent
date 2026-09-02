import type { SessionState } from "./session-state";

export interface SessionStatusDTO {
    session_id: string;
    state: SessionState;
}
