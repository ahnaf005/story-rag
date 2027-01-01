"use client";

import Alert from "@mui/material/Alert";
import Chip from "@mui/material/Chip";
import Stack from "@mui/material/Stack";
import Typography from "@mui/material/Typography";
import { useState } from "react";
import SectionCard from "@/components/chat/SectionCard";
import type { ChatAnswer } from "@/lib/api";

interface Props {
  id: string;
  result: ChatAnswer;
}

export default function AnswerMessage({ id, result }: Props) {
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const cardId = (n: number) => `${id}-section-${n}`;

  function showSection(n: number) {
    setHighlighted(n);
    document.getElementById(cardId(n))?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  return (
    <Stack spacing={2}>
      <Typography component="div" sx={{ whiteSpace: "pre-line", overflowWrap: "anywhere" }}>
        {result.answer.split(/(\[\d+\])/).map((part, index) => {
          const n = Number(/^\[(\d+)\]$/.exec(part)?.[1]);
          return result.sections.some((section) => section.n === n) ? (
            <Chip
              key={index}
              label={n}
              size="small"
              color="primary"
              variant="outlined"
              aria-label={`Show section ${n}`}
              onClick={() => showSection(n)}
              sx={{ height: 20, mx: 0.25 }}
            />
          ) : (
            part
          );
        })}
      </Typography>
      {result.low_confidence && result.sections.length > 0 && (
        <Alert severity="warning" variant="outlined">
          These are the closest sections, but they probably don&apos;t answer the question.
        </Alert>
      )}
      {result.sections.map((section) => (
        <SectionCard
          key={section.n}
          id={cardId(section.n)}
          section={section}
          highlighted={highlighted === section.n}
        />
      ))}
    </Stack>
  );
}
