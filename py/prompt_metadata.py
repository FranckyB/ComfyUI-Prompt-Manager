"""The prompt a Prompt Manager node output, written into the workflow and API prompt that save nodes embed, so a
saved file carries it as typed text instead of a link to the node that fed it.

The graph in that file is the one captured when the run was queued. The node can still be showing "use the
connected prompt" and an empty box; the copy embedded by a save node is patched here, the same way a seed node
patches the seed it actually used.
"""


def get_workflow_node(extra_pnginfo, node_id):
    """Find workflow node by id, including nested subgraphs (id chains like a:b:c)."""
    _graph, node = _find_graph_and_node(extra_pnginfo, node_id)
    return node


def _find_graph_and_node(extra_pnginfo, node_id):
    """The graph that owns `node_id` (root workflow or the subgraph it sits in) and the node itself."""
    if not isinstance(extra_pnginfo, dict):
        return None, None

    workflow = extra_pnginfo.get("workflow")
    if not isinstance(workflow, dict):
        return None, None

    definitions = workflow.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) and isinstance(definitions.get("subgraphs"), list) else []
    graph = workflow
    nodes_list = graph.get("nodes") if isinstance(graph.get("nodes"), list) else []
    found = None
    for part in str(node_id).split(":"):
        found = next((n for n in nodes_list if isinstance(n, dict) and str(n.get("id")) == part), None)
        if not isinstance(found, dict):
            return None, None

        subgraph = next((sg for sg in subgraphs if isinstance(sg, dict) and str(sg.get("id")) == str(found.get("type"))), None)
        if isinstance(subgraph, dict) and isinstance(subgraph.get("nodes"), list):
            graph = subgraph
            nodes_list = subgraph.get("nodes", [])

    return graph, found


def _write_widget(widgets, named, name, value, fallback_index):
    """Set `name` in the named widget map and in the values list.

    The frontend saves both. Restoring from the named map ignores a list-only edit, which left the prompt-input
    toggle on and the text empty. The list index matches the named-key order when every widget up to this one is
    serialized; otherwise the caller's index is the fallback.
    """
    old = None
    had_named = isinstance(named, dict) and name in named
    if isinstance(named, dict):
        old = named.get(name)
        named[name] = value

    if isinstance(widgets, dict):
        widgets[name] = value
        return

    if not isinstance(widgets, list):
        return

    if had_named:
        index = list(named).index(name)
        if index < len(widgets) and widgets[index] == old:
            widgets[index] = value
            return

    if isinstance(fallback_index, int) and 0 <= fallback_index < len(widgets):
        widgets[fallback_index] = value


def _same_id(left, right):
    return left == right or str(left) == str(right)


def _drop_workflow_link(graph, node, link_input):
    """Disconnect `link_input` on this node and drop that link, so the saved graph uses the typed text."""
    if not isinstance(graph, dict) or not isinstance(node, dict):
        return

    inputs = node.get("inputs")
    if not isinstance(inputs, list):
        return

    link_id = None
    for slot in inputs:
        if isinstance(slot, dict) and slot.get("name") == link_input and slot.get("link") is not None:
            link_id = slot.get("link")
            slot["link"] = None
            break
    if link_id is None:
        return

    links = graph.get("links")
    if not isinstance(links, list):
        return

    kept = []
    for link in links:
        origin_id = origin_slot = None
        matched = False
        if isinstance(link, (list, tuple)) and link and _same_id(link[0], link_id):
            matched = True
            if len(link) > 2:
                origin_id, origin_slot = link[1], link[2]
        elif isinstance(link, dict) and _same_id(link.get("id"), link_id):
            matched = True
            origin_id, origin_slot = link.get("origin_id"), link.get("origin_slot")
        if not matched:
            kept.append(link)
            continue
        _remove_output_link(graph, origin_id, origin_slot, link_id)
    graph["links"] = kept


def _remove_output_link(graph, origin_id, origin_slot, link_id):
    nodes = graph.get("nodes") if isinstance(graph.get("nodes"), list) else []
    origin = next((n for n in nodes if isinstance(n, dict) and _same_id(n.get("id"), origin_id)), None)
    outputs = origin.get("outputs") if isinstance(origin, dict) else None
    if not isinstance(outputs, list) or isinstance(origin_slot, bool) or not isinstance(origin_slot, int):
        return
    if origin_slot < 0 or origin_slot >= len(outputs):
        return
    slot = outputs[origin_slot]
    if isinstance(slot, dict) and isinstance(slot.get("links"), list):
        slot["links"] = [item for item in slot["links"] if not _same_id(item, link_id)]


def record_prompt(unique_id, text, extra_pnginfo, api_prompt, toggle, link_input, text_index):
    """Store `text` as the node's typed prompt with its input `toggle` off and drop the `link_input` link.

    `text_index` is the text widget's position in `widgets_values` when the workflow has no named widget map.
    The toggle is widget 2 on every Prompt Manager node.
    """
    node_id = str(unique_id) if unique_id is not None else ""
    if not node_id:
        return

    graph, workflow_node = _find_graph_and_node(extra_pnginfo, node_id)
    if isinstance(workflow_node, dict):
        widgets = workflow_node.get("widgets_values")
        named = workflow_node.get("widgets_values_named")
        if not isinstance(named, dict):
            named = None
        _write_widget(widgets, named, toggle, False, 2)
        _write_widget(widgets, named, "text", text, text_index)
        _drop_workflow_link(graph, workflow_node, link_input)

    inputs = api_prompt.get(node_id, {}).get("inputs") if isinstance(api_prompt, dict) else None
    if isinstance(inputs, dict):
        inputs[toggle] = False
        inputs["text"] = text
        inputs.pop(link_input, None)
