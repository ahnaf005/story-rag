"use client";

import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import Card from "@mui/material/Card";
import CardContent from "@mui/material/CardContent";
import Chip from "@mui/material/Chip";
import LinearProgress from "@mui/material/LinearProgress";
import Stack from "@mui/material/Stack";
import Typography from "@mui/material/Typography";
import { useState } from "react";
import { locationOf, type Section } from "@/lib/api";

interface Props {
  id: string;
  section: Section;
  highlighted: boolean;
}

export default function SectionCard({ id, section, highlighted }: Props) {
  const [expanded, setExpanded] = useState(false);
  // Roughly what fits in 6 lines on a phone.
  const long = section.text.length > 240 || section.text.split("\n").length > 6;
  const percent = Math.round(Math.min(Math.max(section.similarity, 0), 1) * 100);

  return (
    <Card
      id={id}
      variant="outlined"
      sx={{
        scrollMarginTop: 80,
        transition: "border-color 0.3s",
        borderColor: highlighted ? "primary.main" : undefined,
      }}
    >
      <CardContent>
        <Typography variant="subtitle2" component="h3">
          [{section.n}] {section.title}
        </Typography>
        <Stack direction="row" sx={{ alignItems: "center", flexWrap: "wrap", gap: 1, my: 1 }}>
          <Chip size="small" label={section.collection} />
          <Typography variant="caption" color="textSecondary">
            {locationOf(section)}
          </Typography>
          <Box sx={{ flexGrow: 1 }} />
          <LinearProgress
            variant="determinate"
            value={percent}
            aria-label="Similarity"
            sx={{ width: 80, borderRadius: 1 }}
          />
          <Typography variant="caption" color="textSecondary">
            {percent}% similar
          </Typography>
        </Stack>
        <Typography
          variant="body2"
          sx={{
            whiteSpace: "pre-line",
            overflowWrap: "anywhere",
            ...(long && !expanded && {
              display: "-webkit-box",
              WebkitBoxOrient: "vertical",
              WebkitLineClamp: 6,
              overflow: "hidden",
            }),
          }}
        >
          {section.text}
        </Typography>
        {long && (
          <Button
            size="small"
            sx={{ mt: 1 }}
            aria-expanded={expanded}
            onClick={() => setExpanded(!expanded)}
          >
            {expanded ? "Show less" : "Show more"}
          </Button>
        )}
      </CardContent>
    </Card>
  );
}
