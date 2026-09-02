import type { MessageDTO } from "./message-dto";

export interface ConversationDTO {
    messages: MessageDTO[];
    index: number;
}
