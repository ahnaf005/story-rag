"use client";

import SendIcon from "@mui/icons-material/Send";
import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import Chip from "@mui/material/Chip";
import CircularProgress from "@mui/material/CircularProgress";
import IconButton from "@mui/material/IconButton";
import MenuItem from "@mui/material/MenuItem";
import Paper from "@mui/material/Paper";
import Stack from "@mui/material/Stack";
import TextField from "@mui/material/TextField";
import ToggleButton from "@mui/material/ToggleButton";
import ToggleButtonGroup from "@mui/material/ToggleButtonGroup";
import Typography from "@mui/material/Typography";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import AnswerMessage from "@/components/chat/AnswerMessage";
import ErrorSnackbar from "@/components/ErrorSnackbar";
import {
  askQuestion,
  errorMessage,
  getDocument,
  getStoryFilters,
  type ChatAnswer,
  type Collection,
  type Scope,
  type StoryFilters,
  type Turn,
} from "@/lib/api";

const MAX_HISTORY_TURNS = 6;
/** Shows the "All ..." choice in a menu whose value is empty. */
const SHOW_ALL = { select: { displayEmpty: true }, inputLabel: { shrink: true } };

interface Exchange {
  question: string;
  result: ChatAnswer | null; // null while waiting
  documentId: string | null; // set when only one document was searched
}

/**
 * Earlier turns about the same document (or about all of them), for follow-up questions.
 * Citation numbers are left out, because they belong to older sections.
 */
function toHistory(exchanges: Exchange[], documentId: string | null): Turn[] {
  return exchanges
    .filter((exchange) => exchange.documentId === documentId)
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
  const [filters, setFilters] = useState<StoryFilters>({ plots: [], models: [] });
  const [plot, setPlot] = useState("");
  const [model, setModel] = useState("");
  const router = useRouter();
  const documentId = useSearchParams().get("document");
  const [loaded, setLoaded] = useState<{ id: string; title: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const latest = useRef<HTMLDivElement>(null);
  const waiting = exchanges.at(-1)?.result === null;

  useEffect(() => {
    latest.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [exchanges.length]);

  useEffect(() => {
    getStoryFilters().then(setFilters, (e) => setError(errorMessage(e)));
  }, []);

  useEffect(() => {
    if (!documentId) return;
    let current = true;
    getDocument(documentId).then(
      ({ id, title }) => current && setLoaded({ id, title }),
      (e) => {
        if (!current) return;
        setError(errorMessage(e));
        router.replace("/");
      },
    );
    return () => {
      current = false;
    };
  }, [documentId, router]);

  async function send() {
    const question = input.trim();
    if (!question || waiting) return;
    const scope: Scope = documentId
      ? { collection: "all", document_id: documentId }
      : collection === "stories"
        ? { collection, plot: plot ? Number(plot) : undefined, model: model || undefined }
        : { collection };
    setInput("");
    setExchanges([...exchanges, { question, result: null, documentId }]);
    try {
      const result = await askQuestion(question, scope, toHistory(exchanges, documentId));
      setExchanges([...exchanges, { question, result, documentId }]);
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
        {documentId ? (
          <Chip
            color="primary"
            variant="outlined"
            label={`Only: ${loaded?.id === documentId ? loaded.title : "…"}`}
            onDelete={() => router.replace("/")}
            sx={{ mb: 1, maxWidth: "100%" }}
          />
        ) : (
          <Stack direction="row" sx={{ flexWrap: "wrap", alignItems: "center", gap: 1, mb: 1 }}>
            <ToggleButtonGroup
              exclusive
              size="small"
              value={collection}
              onChange={(_, value) => value && setCollection(value)}
              aria-label="Where to search"
            >
              <ToggleButton value="all">All</ToggleButton>
              <ToggleButton value="stories">Stories</ToggleButton>
              <ToggleButton value="uploads">Uploads</ToggleButton>
            </ToggleButtonGroup>
            {collection === "stories" && (
              <>
                <TextField
                  select
                  size="small"
                  label="Plot"
                  value={plot}
                  onChange={(event) => setPlot(event.target.value)}
                  sx={{ minWidth: 110 }}
                  slotProps={SHOW_ALL}
                >
                  <MenuItem value="">All plots</MenuItem>
                  {filters.plots.map((n) => (
                    <MenuItem key={n} value={String(n)}>
                      Plot {n}
                    </MenuItem>
                  ))}
                </TextField>
                <TextField
                  select
                  size="small"
                  label="Model"
                  value={model}
                  onChange={(event) => setModel(event.target.value)}
                  sx={{ minWidth: 130 }}
                  slotProps={SHOW_ALL}
                >
                  <MenuItem value="">All models</MenuItem>
                  {filters.models.map((name) => (
                    <MenuItem key={name} value={name}>
                      {name}
                    </MenuItem>
                  ))}
                </TextField>
              </>
            )}
          </Stack>
        )}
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
