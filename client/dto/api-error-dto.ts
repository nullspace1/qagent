import type { JsonValue } from "./json-value";

export interface APIErrorDTO {
    error: string;
    details?: JsonValue;
}
