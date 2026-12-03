# 🔑 BTC Puzzle 71 Solver

**A distributed, multi-GPU Bitcoin Puzzle #71 search engine written in Python + CUDA.**
One central server hands out work; any number of GPU clients on separate computers pull chunks, scan them, and report back.

![Server](server.png)

---

## 📌 Table of contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Search range](#-search-range)
- [Work distribution](#-work-distribution)
- [Chunk queue](#-chunk-queue)
- [Priority control (Chunk Manager)](#-priority-control-chunk-manager)
- [Match handling](#-match-handling)
- [Performance](#-performance)
- [Screenshots](#-screenshots)
- [Design philosophy](#-design-philosophy)
- [Contact](#-contact)

---

## 🧭 Overview

The project searches for the private key of Bitcoin Puzzle #71 by scanning a defined keyspace with GPU acceleration.
It runs multiple GPU workers on one machine **and** scales out across many machines connected to a single server.

## ✨ Features

| | Feature |
|---|---|
| ⚡ | Python + CUDA implementation for maximum speed |
| 🖥️ | Multi-GPU support on a single system |
| 🌐 | Server–client architecture: GPUs on separate computers, one server |
| 📦 | Pre-built chunk queue on the server, so clients never wait |
| 🎯 | Manager can **prioritize** chunks, groups of chunks, or whole ranges |
| 📈 | Automatic progress tracking and result persistence |
| 🔧 | Scalable keyspace: easy to adapt to any range or puzzle |
| 📧 | Optional email notification when a solution is found |

![Server features](server_features.png)

## 🏗️ Architecture

Different GPU models, each running on its own computer, connect as clients to the same server.

```mermaid
flowchart LR
    subgraph Server
        Q[("Chunk queue<br/>10,000 prepared chunks")]
        M["Chunk Manager<br/>(priority control)"]
        DB[("Progress database")]
        M -- promote / reorder --> Q
    end

    C1["Client 1<br/>RTX 3080 Ti"] -- request chunk --> Q
    C2["Client 2<br/>RTX 5070"] -- request chunk --> Q
    C3["Client 3<br/>RTX 3060 Ti"] -- request chunk --> Q
    C4["Client N<br/>other GPU"] -- request chunk --> Q

    C1 -- "chunk_id, date/time, client_id" --> DB
    C2 -- report done --> DB
    C3 -- report done --> DB
    C4 -- report done --> DB
```

## 🔢 Search range

Default range:

```
0x400000000000000000  →  0x7FFFFFFFFFFFFFFFFF
```

The range can be adjusted to target other puzzles or custom keyspaces.

## 🧩 Work distribution

- The total range is split into chunks of **79,257,600,000 keys** each.
- That gives **14,895,626,675 chunks in total** across the whole range.
- Clients receive chunks from the server's queue (randomly filled, so work is spread across the range).
- After finishing a chunk, the client reports back: `chunk_id`, `completion date & time`, `client_id`.

## 📬 Chunk queue

The server does not generate work on demand. It keeps a **ready-made queue** so any client request is answered instantly.

| Parameter | Value |
|---|---|
| Queue size | **10,000** prepared chunks |
| Refill trigger | When the queue drops to **5,000** chunks |
| Served to | Any client, on request |

```
 10,000 ──► clients keep requesting ──► 5,000 ──► refill ──► back to full
```

## 🎚️ Priority control (Chunk Manager)

The manager lets you steer the search without stopping anything. You can promote:

- 🔹 a **single chunk**
- 🔹 a **group** of chunks
- 🔹 a whole **range** of chunks

Promoted chunks are placed in the queue **according to their priority**, so the next free client picks them up first.

![Chunk control](chunk_control.png)

![Database manager](database%20manager.png)

## 🚨 Match handling

When a private key matching Puzzle #71 is found:

1. The server **immediately stops all active clients**
2. The result is **saved to disk**
3. An **email notification** can be sent automatically

## 🚀 Performance

| GPU | Speed |
|---|---:|
| RTX 3080 Ti | **49-53s/chunk; 1.5*10^9 key/s** |
| RTX 5070 | **50s/chunk; 1.5*10^9 key/s** |
| RTX 3070 | **90s/chunk; 880 Mkey/s** |
| RTX 3060 Ti | **108s/chunk; 733 Mkey/s** |
| RTX 5060 | **82s/chunk; 966 Mkey/s** |
| RTX 3060 | **136s/chunk; 582 Mkey/s** |
| Quadro P2000 | **10.8 Mkey/s** |

*All figures measured after the latest optimization.*

## 🖼️ Screenshots

**Clients**

| Client | Client (second GPU / machine) |
|---|---|
| ![Client](client.png) | ![Client 2](client2.PNG) |

**Server**

![Server](server.png)

## 🎯 Design philosophy

This project does not aim to be a fancy or visually impressive interface.
It focuses on being a **minimalistic, powerful search engine**, optimized for speed, scalability, and distributed GPU computation.

## 🔬 Use case

Research and experimentation with GPU-accelerated cryptographic searches.

## 📧 Contact

Interested? Email me: `your-email@example.com`
