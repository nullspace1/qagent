import type { Dependencies } from "./dependencies";
import type { JsonValue } from "./json-value";
import type { MessageDTO } from "./message-dto";

export interface SessionDTO {
    id: string;
    created_at: number;
    tools: JsonValue[];
    messages: MessageDTO[];
    agent_state: JsonValue[];
    listeners: JsonValue[];
    dependencies: Dependencies;
    agent_settings: JsonValue;
    run_settings: JsonValue;
}
