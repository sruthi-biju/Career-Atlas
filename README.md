# Career Atlas

Explore the 46 career profiles and four stream guides in `notes/` in a 3D graph. Select a node or search in the side panel to read a note and follow its related paths.

## Run on Windows

With Python 3.14 and Node.js 24 installed, run these commands from the project folder in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_graph.py --compare
npm.cmd ci
npm.cmd run dev
```

Open [Career Atlas on localhost](http://localhost:5173/). The generated `web/public/graph_data.json` is included, so `npm.cmd ci` and `npm.cmd run dev` are enough to view the supplied notes. Use `npm.cmd run build` to create a static build in `web/dist/` and `npm.cmd run preview` to preview it locally.

## Navigate the graph

- The decentralized graph shows cluster links and links from the notes. Hover over a node to preview its note, or click to open the full note and emphasize its connections. Drag to orbit or scroll to zoom.
- Select **Enable camera** to use hand controls. The browser processes video frames on the device.
- Point with your index finger to preview a note. Raise your index and middle fingers together to select it.
- Touch your thumb and index finger together to start zooming. Move them apart to zoom in, and bring them closer to zoom out.
- Close your hand into a fist to start rotating the graph. Show your open palm to stop it.

## Regenerate the graph

`build_graph.py` defaults to six data-driven clusters. Run a five-cluster build with diagnostics using the same source notes.

```powershell
.\.venv\Scripts\python.exe build_graph.py --clusters 5 --compare
```

The first local build downloads the MiniLM model and caches embeddings in `.cache/`. Local mode processes the Markdown on your machine. For Gemini embeddings, set `GEMINI_API_KEY` in your terminal environment and run `build_graph.py --provider gemini`. That command sends the text being embedded to Gemini.
