# Open Content Books: Read Them Free, Buy Them If They Earn It

*By Mark Watson*

*Why my AI books live in public GitHub repositories, can be read online at no cost, and are also sold on Leanpub.*

I wrote my first books for traditional publishers: Springer-Verlag, McGraw-Hill, Morgan Kaufmann, Wiley. That model worked, but it had a built-in distance between the book and the reader. The manuscript was invisible until publication, the example code shipped on a CD-ROM or a dead FTP site, and by the time a typo was reported the edition was already printed. When I moved to self-publishing on Leanpub, two things became possible that had not been possible before: I could publish early and update often, and I could give readers a complete free online edition while still selling the book.

The GitHub part came later and felt inevitable. My manuscripts were already Markdown, my examples were already in repositories, and the build tooling was already scripted. Once a book is Markdown in a public repository, hiding the text makes no sense. So the model I settled on is simple: **the manuscript is public, the complete book is free to read online, the paid edition is a convenience and a way to support the work, and the license treats prose and code differently.**

## The manuscript belongs in the repository

Most of my books live in public GitHub repositories containing the chapter sources, the example code, and the files used to build the Leanpub edition. Readers can see how the book is assembled, follow corrections, and run the examples without retyping them from a page. This keeps me honest in a way a PDF cannot: if an example does not run, someone will say so, usually with a stack trace and often with a patch. A typo report arrives as an issue with a line number instead of an email I answer three months later.

It also makes the book inspectable. A reader who doubts a claim can look at the code that produced the result, and a reader who wants to adapt an example can copy it into their own project the same day. For technical material, that is worth more than a polished PDF.

## Free to read is not a marketing sample

Each book below has a Leanpub page where the current edition can be read in a browser at no cost. This is the whole book, not a teaser chapter. If a book is not useful to you, you have lost nothing but the time it takes to skim it. If it is useful, the paid edition gives you EPUB, PDF, and MOBI files, offline reading, and a notification when I publish a new edition; updates are free for people who bought an earlier one.

I would rather have ten thousand readers than a hundred buyers. Some of those readers buy later, some report a bug, and some write to tell me how they used an example in production. That feedback loop is worth more than a paywall, and it is the main reason the free edition exists.

## Two licenses, on purpose

The books are open content, not open source. Each title states its own Creative Commons terms on its Leanpub page, and the terms vary: some titles allow straightforward attribution reuse, while others add non-commercial, no-derivatives, or share-alike conditions. The book in this repository uses the "share and share alike, no modifications, no commercial reuse" terms. The example code is Apache 2 licensed.

The asymmetry between prose and code is deliberate. Prose is a finished argument. A modified edition that still carries my name would misrepresent the book, so titles under no-derivatives terms permit reading, sharing, and quoting with attribution, but not altered editions; titles under share-alike terms allow derivatives only if they keep the same license. Commercial reuse is excluded where the title says non-commercial. Code is a tool. Apache 2 lets you paste an example into your project, change it, and ship it, which is exactly what example code is for. Where an example depends on a third-party library, check that library's license before you rely on it in production; I link the repositories so you can.

## Small books, current editions

My books are meant to be worked through in a few hours, not read cover to cover like a textbook. Chapters are written to stand on their own, so you can start with the one you need. I update books a few times a year, and Leanpub notifies readers when a new edition is available. Because the free edition is the current manuscript, an outdated version does not linger online next to the corrected one.

This is the practical advantage of open content over a printed book: the text can track the tools. Local model runners, agent frameworks, and cloud APIs change quickly enough that a two-year-old chapter can be actively misleading. Publishing early and revising often is a better fit for this material than freezing it.

## One idea, many languages

I recommend not having an "always use one programming language" mindset. The same practical AI material appears in Common Lisp, Clojure, Scheme (Gerbil and Racket), Haskell, Prolog, Python, Java, Scala, TypeScript, and Swift. The point is not syntax. Each language makes different parts of a design visible: a logic engine in Prolog, a knowledge graph in Clojure, a local agent loop in Python, a type-safe pipeline in Scala or TypeScript. Seeing a knowledge-graph extraction example in two languages teaches more about the design than two chapters in one language.

The open-content model makes that portfolio feasible. A small book per ecosystem, shared examples, and code that readers can adapt without asking permission is a better way to cover a polyglot field than one enormous book that tries to be everything.

## What open content is not

It is not free labor. Writing, testing, and editing still take months, and my wife Carol edits every book. Purchases fund the next edition and keep the free edition available. It is also not a claim that every book should be free; it is a claim that technical books benefit from being inspectable, runnable, and correctable. A book that can be read before it is bought has to earn its price on the content, which is a useful discipline for the author.

## The books

All of these can be read online free; the Leanpub page is also where you can buy the EPUB/PDF edition.

| Book | Read free | Buy |
| --- | --- | --- |
| Practical Python Artificial Intelligence Programming *(the book in this repository)* | [Read online](https://leanpub.com/pythonai/read) | [Leanpub](https://leanpub.com/pythonai) |
| Practical Artificial Intelligence With Scala | [Read online](https://leanpub.com/ScalaAI/read) | [Leanpub](https://leanpub.com/ScalaAI) |
| The Rise of Local Coding Agents | [Read online](https://leanpub.com/local-coding-agents/read) | [Leanpub](https://leanpub.com/local-coding-agents) |
| Practical AI Programming with Prolog | [Read online](https://leanpub.com/AI-Prolog/read) | [Leanpub](https://leanpub.com/AI-Prolog) |
| Practical TypeScript Artificial Intelligence Programming | [Read online](https://leanpub.com/typescriptai/read) | [Leanpub](https://leanpub.com/typescriptai) |
| Winning Big With Small AI | [Read online](https://leanpub.com/small-ai/read) | [Leanpub](https://leanpub.com/small-ai) |
| Gerbil Scheme in Action | [Read online](https://leanpub.com/Gerbil-Scheme/read) | [Leanpub](https://leanpub.com/Gerbil-Scheme) |
| LM Studio in Action: Building Safe, Private AI with LLMs, Function Calling and Agents with MCP | [Read online](https://leanpub.com/LMstudio/read) | [Leanpub](https://leanpub.com/LMstudio) |
| Ollama in Action: Building Safe, Private AI with LLMs, Function Calling and Agents | [Read online](https://leanpub.com/ollama/read) | [Leanpub](https://leanpub.com/ollama) |
| Practical AI with Google: A Solo Knowledge Worker's Guide to Gemini, AI Studio, and LLM APIs | [Read online](https://leanpub.com/solo-ai/read) | [Leanpub](https://leanpub.com/solo-ai) |
| Safe For Humans AI | [Read online](https://leanpub.com/safe-for-humans-AI/read) | [Leanpub](https://leanpub.com/safe-for-humans-AI) |
| LangChain and LlamaIndex Projects Lab Book: Hooking Large Language Models Up to the Real World | [Read online](https://leanpub.com/langchain/read) | [Leanpub](https://leanpub.com/langchain) |
| Practical Artificial Intelligence Development With Racket | [Read online](https://leanpub.com/racket-ai/read) | [Leanpub](https://leanpub.com/racket-ai) |
| Practical Artificial Intelligence Programming With Clojure | [Read online](https://leanpub.com/clojureai/read) | [Leanpub](https://leanpub.com/clojureai) |
| Artificial Intelligence Using Swift | [Read online](https://leanpub.com/SwiftAI/read) | [Leanpub](https://leanpub.com/SwiftAI) |
| A Lisp Programmer Living in Python-Land: The Hy Programming Language | [Read online](https://leanpub.com/hy-lisp-python/read) | [Leanpub](https://leanpub.com/hy-lisp-python) |
| Haskell Tutorial and Cookbook | [Read online](https://leanpub.com/haskell-cookbook/read) | [Leanpub](https://leanpub.com/haskell-cookbook) |
| Loving Common Lisp, or the Savvy Programmer's Secret Weapon | [Read online](https://leanpub.com/lovinglisp/read) | [Leanpub](https://leanpub.com/lovinglisp) |
| Practical Artificial Intelligence Programming With Java | [Read online](https://leanpub.com/javaai/read) | [Leanpub](https://leanpub.com/javaai) |

## An example from this repository: Practical Python Artificial Intelligence Programming

![Practical Python Artificial Intelligence Programming cover](manuscript/resources/title.jpeg)

This is the book whose manuscript and source code are in this repository, and it is a fair example of the whole approach. It is a practical, four-to-five-hour introduction to AI for Python programmers rather than a textbook to be read start to finish: chapters are independent enough that you can begin with anomaly detection, a chess engine, or local LLMs and work outward from there. The material runs from classic machine learning, regression and clustering, exploratory data analysis, and anomaly detection through deep learning basics, NLP, image generation, reinforcement learning, and recommender systems, then into transformers, public LLM APIs, local models, a text adventure game, semantic web and LLM integration, agent harnesses, recursive language models, symbolic AI, genetic programming, Rete-based expert systems, a pure-Python chess engine, knowledge representation with graph and relational databases, the Open Knowledge Format, and symbolic math. The common thread is practical work that used to be difficult and is now tractable with modern libraries, plus enough symbolic and historical material to show where the ideas came from.

The book also demonstrates the publishing model directly. The complete manuscript is in `manuscript/`, the runnable examples are in `source-code/` with one directory per chapter and `uv` for dependency management, the prose is under the Creative Commons share-and-share-alike license, and the code is Apache 2 licensed. You can read the current edition free at [leanpub.com/pythonai/read](https://leanpub.com/pythonai/read), buy the EPUB/PDF edition at [leanpub.com/pythonai](https://leanpub.com/pythonai), or clone the repository and run the examples first. Corrections arrive as GitHub issues against the same files I edit, and Leanpub readers are notified when a new edition is ready. If an example saves you an afternoon, buying the book is the simplest way to keep the free edition coming.

## Reading and buying

Start with the free online edition of whichever book matches the language or problem you are working on. If it earns its place on your shelf, buy the Leanpub edition; if you find an error, open an issue on the GitHub repository; if a repository is useful, star it. That is the whole transaction, and it works better than a paywall.

You can find the full list on [Leanpub](https://leanpub.com/u/markwatson), the repositories on [GitHub](https://github.com/mark-watson), and everything else on [markwatson.com](https://markwatson.com).
