import type { JsonValue } from "./json-value";

export interface MessageDTO {
    timestamp: string;
    id: string;
    message_type: string;
    [key: string]: JsonValue;
}
