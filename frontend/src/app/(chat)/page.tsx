import { Suspense } from "react";
import Chat from "@/components/chat/Chat";

export default function ChatPage() {
  // Chat reads the URL (?document=...), which is only known in the browser.
  return (
    <Suspense>
      <Chat />
    </Suspense>
  );
}
