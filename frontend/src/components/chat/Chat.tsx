"use client";

import SendIcon from "@mui/icons-material/Send";
import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import CircularProgress from "@mui/material/CircularProgress";
import IconButton from "@mui/material/IconButton";
import Paper from "@mui/material/Paper";
import Stack from "@mui/material/Stack";
import TextField from "@mui/material/TextField";
import ToggleButton from "@mui/material/ToggleButton";
import ToggleButtonGroup from "@mui/material/ToggleButtonGroup";
import Typography from "@mui/material/Typography";
import { useEffect, useRef, useState } from "react";
import AnswerMessage from "@/components/chat/AnswerMessage";
import ErrorSnackbar from "@/components/ErrorSnackbar";
import { askQuestion, errorMessage, type ChatAnswer, type Collection, type Turn } from "@/lib/api";

const MAX_HISTORY_TURNS = 6;

interface Exchange {
  question: string;
  result: ChatAnswer | null; // null while waiting
}

/** Earlier turns, without citation numbers: those belong to older sections. */
function toHistory(exchanges: Exchange[]): Turn[] {
  return exchanges
    .flatMap(({ question, result }): Turn[] =>
      result
        ? [
            { role: "user", content: question },
            { role: "assistant", content: result.answer.replace(/\s?\[\d+\]/g, "") },
          ]
        : [],
    )
    .slice(-MAX_HISTORY_TURNS);
}

export default function Chat() {
  const [exchanges, setExchanges] = useState<Exchange[]>([]);
  const [input, setInput] = useState("");
  const [collection, setCollection] = useState<Collection | "all">("all");
  const [error, setError] = useState<string | null>(null);
  const latest = useRef<HTMLDivElement>(null);
  const waiting = exchanges.at(-1)?.result === null;

  useEffect(() => {
    latest.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [exchanges.length]);

  async function send() {
    const question = input.trim();
    if (!question || waiting) return;
    setInput("");
    setExchanges([...exchanges, { question, result: null }]);
    try {
      const result = await askQuestion(question, collection, toHistory(exchanges));
      setExchanges([...exchanges, { question, result }]);
    } catch (e) {
      // Put the question back so it can be sent again.
      setExchanges(exchanges);
      setInput(question);
      setError(errorMessage(e));
    }
  }

  return (
    <Stack spacing={3} sx={{ maxWidth: 800, mx: "auto", minHeight: "calc(100dvh - 140px)" }}>
      <Stack direction="row" sx={{ alignItems: "center", justifyContent: "space-between" }}>
        <Typography variant="h4" component="h1">
          Chat
        </Typography>
        {exchanges.length > 0 && (
          <Button onClick={() => setExchanges([])} disabled={waiting}>
            New chat
          </Button>
        )}
      </Stack>

      <Stack spacing={4} sx={{ flexGrow: 1 }} aria-live="polite">
        {exchanges.length === 0 && (
          <Typography color="textSecondary">
            Ask about the stories or your own documents. Every answer shows the sections it came
            from.
          </Typography>
        )}
        {exchanges.map(({ question, result }, index) => (
          <Stack
            key={index}
            spacing={2}
            ref={index === exchanges.length - 1 ? latest : undefined}
            sx={{ scrollMarginTop: 80 }}
          >
            <Paper
              sx={{
                alignSelf: "flex-end",
                maxWidth: "85%",
                px: 2,
                py: 1,
                bgcolor: "primary.main",
                color: "primary.contrastText",
                whiteSpace: "pre-line",
                overflowWrap: "anywhere",
              }}
            >
              {question}
            </Paper>
            {result ? (
              <AnswerMessage id={`answer-${index}`} result={result} />
            ) : (
              <CircularProgress size={24} aria-label="Looking for an answer" />
            )}
          </Stack>
        ))}
      </Stack>

      <Box sx={{ position: "sticky", bottom: 0, py: 2, bgcolor: "background.default" }}>
        <ToggleButtonGroup
          exclusive
          size="small"
          value={collection}
          onChange={(_, value) => value && setCollection(value)}
          aria-label="Where to search"
          sx={{ mb: 1 }}
        >
          <ToggleButton value="all">All</ToggleButton>
          <ToggleButton value="stories">Stories</ToggleButton>
          <ToggleButton value="uploads">Uploads</ToggleButton>
        </ToggleButtonGroup>
        <Stack
          component="form"
          direction="row"
          spacing={1}
          onSubmit={(event) => {
            event.preventDefault();
            void send();
          }}
        >
          <TextField
            fullWidth
            multiline
            maxRows={6}
            label="Your question"
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                void send();
              }
            }}
            slotProps={{ htmlInput: { maxLength: 2000 } }}
          />
          <IconButton
            type="submit"
            color="primary"
            aria-label="Send"
            disabled={waiting || !input.trim()}
            sx={{ alignSelf: "center" }}
          >
            <SendIcon />
          </IconButton>
        </Stack>
      </Box>
      <ErrorSnackbar message={error} onClose={() => setError(null)} />
    </Stack>
  );
}
