"""Read-only tool: order-status lookup over mutable backing data."""
TOOL_VERSION = "v1"
TOOL_DEFINITIONS = [{
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "Look up the current status of an order (read-only).",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]},
    },
}]

class OrderStore:
    def __init__(self):
        self.data = {"ORD-100": "processing", "ORD-200": "shipped"}
        self.call_count = 0
    def get_order_status(self, order_id):
        self.call_count += 1
        return {"order_id": order_id, "status": self.data.get(order_id, "unknown")}
    def set_status(self, order_id, status): self.data[order_id] = status
