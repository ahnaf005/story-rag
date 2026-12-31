"use client";

import AppBar from "@mui/material/AppBar";
import Button from "@mui/material/Button";
import Toolbar from "@mui/material/Toolbar";
import Typography from "@mui/material/Typography";
import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Chat" },
  { href: "/documents", label: "Documents" },
];

export default function NavBar() {
  const pathname = usePathname();

  return (
    <AppBar position="sticky">
      <Toolbar component="nav" sx={{ gap: 1 }}>
        <Typography variant="h6" component="span" sx={{ flexGrow: 1 }}>
          Story RAG
        </Typography>
        {links.map(({ href, label }) => (
          <Button
            key={href}
            component={Link}
            href={href}
            color="inherit"
            variant={pathname === href ? "outlined" : "text"}
            aria-current={pathname === href ? "page" : undefined}
          >
            {label}
          </Button>
        ))}
      </Toolbar>
    </AppBar>
  );
}
