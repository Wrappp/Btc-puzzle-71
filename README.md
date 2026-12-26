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
- [Master & slave server](#-master--slave-server)
- [Progress visualizer](#-progress-visualizer)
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
| 📊 | Graphical **progress visualizer** with day-to-day comparison |
| 🎲 | **Targeted random sampling**: generate 1,000 or 10,000 random chunks inside a chosen range |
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

**Manual priority example:** you add **15,000** chunks to the priority queue.

1. The first fill takes **10,000** of them.
2. At the next refill (queue at 5,000), the **rest of the priority chunks** are added.
3. **Random chunks** are added (up to 10,000) only when all priority chunks have been checked.

## 🎚️ Priority control (Chunk Manager)

The manager lets you steer the search without stopping anything. You can promote:

- 🔹 a **single chunk**
- 🔹 a **group** of chunks
- 🔹 a whole **range** of chunks

Promoted chunks are placed in the queue **according to their priority**, so the next free client picks them up first.

![Chunk control](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/chunk_control.png)

![Database manager](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/database%20manager.png)

### 🎲 Targeted random sampling

If you have a reason to suspect a specific range, you can have the manager **generate 1,000 or 10,000 random chunks inside that range** and check that region.

| Option | Chunks generated |
|---|---:|
| Small sample | 1,000 |
| Large sample | 10,000 |

Generated chunks first go through the **duplicate check** against the progress database (already-checked chunks are skipped), and then enter the **priority queue**, so they are served to clients ahead of regular chunks.

## 🌍 Multiple servers & synchronization

You are not limited to one server. Several servers can run **in different locations**, connected through **VPN** or directly over **LAN**, each serving its own group of GPU clients and keeping its own queue.

Synchronization is run by **one master server**. An optional **slave server** keeps a backup, watches the master and takes over if it stops responding, see [Master & slave server](#-master--slave-server).

```mermaid
flowchart LR
    SL["Slave server<br/>backup + watchdog<br/>(promoted if master is down)"]
    M["MASTER server<br/>collects all checked chunks"]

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

    M <-- sync --> SA
    M <-- sync --> SB
    M <-- sync --> SC
    M <-- "backup / status" --> SL
```

**How a sync works**

1. At the defined period (for example every **120 minutes**, configurable), the **master** calls every server.
2. The master **collects the newly checked chunks** from each server and merges them into its own database.
3. It then **sends every server the chunks checked by the other servers**, so all databases hold the same set of checked chunks.
4. Each server **rechecks its existing queue** (priority chunks included) against the new checked chunks and **removes** any that are already done.
5. Each server **refills its queue** (priority chunks first, then random) up to 10,000, with every new candidate duplicate-checked.

| Setting | Value |
|---|---|
| Connection | VPN or direct LAN |
| Sync interval | Configurable (e.g. every 120 min) |
| Master | One master server; it calls all other servers |
| Slave | Optional; talks only to the master, keeps a backup. If the master does not respond for a defined time, it sends an email and is promoted to master |
| Promotion timeout | Configurable |
| Role flag | Stored on the master–slave link; read by a server when it starts and finds the other one |
| Queue after sync | Rechecked, cleaned and refilled on every sync |
| Shared data | Progress database (completed chunks) |

### 🛡️ Master & slave server

- There is **one master server**. It collects the checked chunks from all servers, merges them, and sends each server the chunks checked by the others.
- An optional **slave server** talks **only to the master** and keeps a backup of its database, so progress data survives even if the master fails.
- The slave also **watches the master**. If the master does not respond for a defined time, the slave **sends an email** that the master is not responding and is **promoted to master**, so synchronization continues.
- Master and slave share a **role flag** (master / slave) over their interconnection. When a server starts, it looks for the other one; if it reaches it, it **reads the flag and takes its role accordingly**, so after a recovery there is still only one master. A recovered old master sees that the other server is now master and **becomes the slave**.
- The master is lightweight. It only stores and merges the checked-chunks database, does no GPU work, and does **not need powerful hardware**.
- If the connection to the master drops, the servers **keep working**: each one refills its own queue locally, and the checked chunks are exchanged at the next successful sync.

### 🔁 Duplicate-work prevention

- Every server holds the **same set of checked chunks** after each sync.
- Every sync **rechecks the whole queue, priority chunks included**, and removes anything another server has already checked. Overlap that is still waiting in a queue is removed **before** it is served.
- Before a chunk enters a queue (random, priority or targeted sample), it is **checked against the progress database**.
- A duplicate can only happen **inside one sync window**: two servers handing the same chunk to a GPU before they have synced. A server finishes only a few hundred chunks per window (for example about 350 with two servers at 120 min), which is small compared with the 10,000-chunk queue.
- With random queue filling, collisions are practically negligible: the keyspace holds about 14.9 billion chunks.
- The sync interval can be **lowered at any time** (e.g. 120 → 60 → 30 min) to shrink the window further.

### 🛑 Stop signal across servers

When a match is found, the server that found it **stops its own clients immediately**, saves the result and can send the email notification. The stop signal reaches the other servers **through the master at the next sync**, so a shorter sync interval means the other servers stop sooner.

## 📊 Progress visualizer

A graphical viewer shows **how many chunks have been checked and where** in the keyspace. Checked areas are colored **green**.

You can compare the current state with:

- 📅 the **previous day**, or
- 🗓️ **any day you define**

so the difference between the two dates is visible at a glance: exactly which parts of the range were covered in between.

**How to read the chart**

| Axis | Meaning |
|---|---|
| **X axis** | The search range, split into equal segments |
| **Y axis** | Number of chunks already checked inside each segment |

Because the range is split into segments, even a huge keyspace (about 14.9 billion chunks) stays readable, and you can see which segments are being covered and which are still untouched.

**Example summary (comparison against a baseline date)**

```
Baseline :  1,245,770 chunks
Today    :  1,479,288 chunks
New      :    233,518 chunks
Range    : 0 – 14,895,626,676
Bin size : 10,003,778 chunk IDs  (1490 bins)
```

The larger green parts of the chart are the segments that gained the most chunks since the baseline.

![Progress comparison](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/compare.png)

![Progress comparison, baseline vs. November](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/compare_november.png)


## 🚨 Match handling

When a private key matching Puzzle #71 is found:

1. The server where the key is found **immediately stops its own active clients** (other servers get the stop signal at the next sync)
2. The result is **saved to disk**
3. An **email notification** can be sent automatically

## 🚀 Performance

Chunk size is **79,257,600,000 keys**, so time per chunk and speed are directly linked.

| GPU | Time / chunk | Speed |
|---|---:|---:|
| RTX 3080 Ti | 49–53 s | ≈ 1.5 × 10⁹ key/s** |
| RTX 5070 | 50 s | ≈ 1.5 × 10⁹ key/s** |
| RTX 3070 | 90 s | 880 Mkey/s** |
| RTX 3060 Ti | 108 s | 733 Mkey/s** |
| RTX 5060 | 82 s | 966 Mkey/s** |
| RTX 3060 | 136 s | 582 Mkey/s** |
| Quadro P1000 | ≈ 2920 s | 27.1 Mkey/s** |
| Quadro P2000 | ≈ 2427 s | 32.6 Mkey/s** |

Revision V2

| GPU | Time / chunk | Speed |
|---|---:|---:|
| RTX 3080 Ti | 44 s | **≈ 1.8 × 10⁹ key/s** |
| RTX 5070 | 38 s | **≈ 2.08 × 10⁹ key/s** |
| RTX 3070 | 68 s | **≈ 1.16 × 10⁹ key/s** |
| RTX 5060 | 62 s | **≈ 1.27 × 10⁹ key/s** |
| RTX 3060 | 116 s | **~ 683 Mkey/s** |
| Quadro P1000 | ≈ 1114 s | **71.1 Mkey/s** |
| Quadro P2000 | ≈ 917 s | **86.4 Mkey/s** |
*All figures measured after the latest optimization.*

## 🖼️ Screenshots

**Clients**

| Client (RTX 5060)| Client (RIG 3 x GPU) | Client (RTX 5070) |
|---|---|---|
| ![Client](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/client%205060.jpg) | ![Client 2](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/2x3080ti_5060.JPG) | ![Client RTX 5070](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/client%205070.jpg) |

**Server**

![Server](https://raw.githubusercontent.com/Wrappp/Btc-puzzle-71/main/server.png)

## 🎯 Design philosophy

This project does not aim to be a fancy or visually impressive interface.
It focuses on being a **minimalistic, powerful search engine**, optimized for speed, scalability, and distributed GPU computation.

## 🔬 Use case

Research and experimentation with GPU-accelerated cryptographic searches.

## 📧 Contact

Questions or feedback? You can contact me through my GitHub profile.

**This project is not for sale and the source is not public.**
