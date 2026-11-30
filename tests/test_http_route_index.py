from codeagents.surfaces.http.router import Route, RouteIndex


def test_index_preserves_linear_match_order_and_captures():
    routes = (
        Route("GET", "generic", pattern="/{namespace}/{name}"),
        Route("GET", "legacy", prefix="/chat"),
        Route("GET", "events", pattern="/chats/{chat_id}/events"),
        Route("GET", "title", prefix="/chats/", suffix="/title"),
        Route("GET", "list", path="/chats", allow_query=False),
    )
    index = RouteIndex(routes)
    for path in (
        "/chats", "/chats?q=1", "/chats/a/title", "/chats/a/title?q",
        "/chats/a%2Fb/events/?q=x/y", "/chats-old", "/unknown/x", "/missing",
    ):
        def matches(candidates):
            return [(r.handler, params) for r in candidates if (params := r.match("GET", path)) is not None]

        assert matches(index.candidates(path)) == matches(routes)
