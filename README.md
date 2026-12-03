# 🔑 BTC Puzzle 71 Solver

**A distributed, multi-GPU Bitcoin Puzzle #71 search engine written in Python + CUDA.**
One central server hands out work; any number of GPU clients on separate computers pull chunks, scan them, and report back.

![Server](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/server.png)

---

## 📌 Table of contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Search range](#-search-range)
- [Work distribution](#-work-distribution)
- [Chunk queue](#-chunk-queue)
- [Priority control (Chunk Manager)](#-priority-control-chunk-manager)
- [Multiple servers & synchronization](#-multiple-servers--synchronization)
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
| 🌍 | **Multiple servers** in different locations (VPN or LAN), synced on a schedule |
| 🔁 | Duplicate-work prevention via a shared, synchronized progress database |
| 📈 | Automatic progress tracking and result persistence |
| 🔧 | Scalable keyspace: easy to adapt to any range or puzzle |
| 📧 | Optional email notification when a solution is found |

![Server features](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/server_features.png)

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

![Chunk control](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/chunk_control.png)

![Database manager](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/database%20manager.png)

## 🌍 Multiple servers & synchronization

You are not limited to one server. Several servers can run **in different locations**, connected through **VPN** or directly over **LAN**, each serving its own group of GPU clients.

```mermaid
flowchart LR
    subgraph Location A
        SA["Server A<br/>own queue"]
        A1["GPU clients"] --> SA
    end
    subgraph Location B
        SB["Server B<br/>own queue"]
        B1["GPU clients"] --> SB
    end
    subgraph Location C
        SC["Server C<br/>own queue"]
        C1["GPU clients"] --> SC
    end

    SA <-- "sync utility<br/>(VPN / LAN)" --> SB
    SB <-- "sync utility<br/>(VPN / LAN)" --> SC
    SA <-- "sync utility<br/>(VPN / LAN)" --> SC
```

**How it works**

1. A **sync utility** runs on a defined period (for example every **120 minutes**, configurable).
2. Each run merges the **progress database** between servers, so every server ends up knowing the same set of completed chunks.
3. When a server fills its own queue (random chunks **or** promoted priority chunks), it **checks each candidate against the shared database** and skips anything already checked.
4. Result: work is not repeated over time, no matter which server or location a GPU is attached to.

| Setting | Value |
|---|---|
| Connection | VPN or direct LAN |
| Sync interval | Configurable (e.g. every 120 min) |
| Queue filling | Random chunks or priority chunks, duplicate-checked |
| Shared data | Progress database (completed chunks) |

### 🔁 Duplicate-work prevention

- Every server holds the **same set of checked chunks** after each sync.
- Before a chunk enters a queue (random or priority), it is **checked against the progress database**. Already-checked chunks are skipped.
- Duplicates can only happen **inside a sync window**: two servers picking the same chunk before they have synced.
- With random queue filling this is practically negligible, because the keyspace holds about 14.9 billion chunks. The window matters mainly for **manually promoted priority ranges** that overlap between servers.
- The sync interval can be **lowered at any time** (e.g. 120 → 60 → 30 min) to shrink the window further.

### 🛑 Stop signal across servers

When a match is found, the server that found it **stops its own clients immediately**, saves the result and can send the email notification. The stop signal reaches the other servers **at the next sync**, so a shorter sync interval means the other servers stop sooner.

## 🚨 Match handling

When a private key matching Puzzle #71 is found:

1. The server where the key is found **immediately stops its own active clients** (other servers get the stop signal at the next sync)
2. The result is **saved to disk**
3. An **email notification** can be sent automatically

## 🚀 Performance

Chunk size is **79,257,600,000 keys**, so time per chunk and speed are directly linked.

| GPU | Time / chunk | Speed |
|---|---:|---:|
| RTX 3080 Ti | 49–53 s | **≈ 1.5 × 10⁹ key/s** |
| RTX 5070 | 50 s | **≈ 1.5 × 10⁹ key/s** |
| RTX 3070 | 90 s | **880 Mkey/s** |
| RTX 3060 Ti | 108 s | **733 Mkey/s** |
| RTX 5060 | 82 s | **966 Mkey/s** |
| RTX 3060 | 136 s | **582 Mkey/s** |
| Quadro P2000 | ≈ 2 h | **10.8 Mkey/s** |

*All figures measured after the latest optimization.*

## 🖼️ Screenshots

**Clients**

| Client | Client (second GPU / machine) |
|---|---|
| ![Client](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/client.png) | ![Client 2](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/client2.PNG) |

**Server**

![Server](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/server.png)

## 🎯 Design philosophy

This project does not aim to be a fancy or visually impressive interface.
It focuses on being a **minimalistic, powerful search engine**, optimized for speed, scalability, and distributed GPU computation.

## 🔬 Use case

Research and experimentation with GPU-accelerated cryptographic searches.

## 📧 Contact

Interested? Email me: `your-email@example.com`
