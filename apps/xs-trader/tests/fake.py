"""A small Binance: checks signatures, fills orders, and breaks on demand (``lose``: do the order, then cut the line)."""
import hashlib
import hmac
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

KEY, SECRET = "k" * 64, "s" * 64
COINS = [f"C{i}USDT" for i in range(8)]


class Fake:
    def __init__(self):
        self.price, self.orders, self.pos = {c: 100.0 for c in COINS}, {}, {}
        self.leverage, self.margin, self.top, self.own = {}, {}, 75, 1000
        self.lose, self.drop, self.fill, self.hedge, self.sent, self.reject = 0, 0, 1.0, False, 0, None
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, d, code=200):
                b = json.dumps(d).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def handle_any(self):
                u = urlsplit(self.path)
                p = dict(parse_qsl(u.query))
                if "signature" in p:
                    body = u.query.rsplit("&signature=", 1)[0]
                    want = hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
                    if self.headers["X-MBX-APIKEY"] != KEY or want != p["signature"]:
                        return self.reply({"code": -1022, "msg": "Signature for this request is not valid."}, 400)
                    if abs(int(p["timestamp"]) - time.time() * 1000) > 5000:
                        return self.reply({"code": -1021, "msg": "Timestamp"}, 400)
                d = fake.answer(self.command, u.path, p)
                if d is None:                                      # the line is cut without an answer
                    return self.connection.close()
                self.reply(d, 400 if isinstance(d, dict) and d.get("code", 0) < 0 else 200)

            do_GET = do_POST = do_DELETE = handle_any

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def do(self, o: dict, qty: float, price: float) -> None:
        q = qty if o["side"] == "BUY" else -qty
        self.pos[o["symbol"]] = round(self.pos.get(o["symbol"], 0) + q, 6)
        done = float(o["executedQty"]) + qty
        o |= {"executedQty": str(round(done, 6)), "avgPrice": str(price)}
        o["status"] = "FILLED" if done >= float(o["origQty"]) - 1e-9 else o["status"]

    def move(self, coin: str, price: float) -> None:
        self.price[coin] = price
        for o in self.orders.values():
            waits = o["symbol"] == coin and o["status"] == "NEW" and o["type"] == "LIMIT"
            if waits and (price >= float(o["price"])) == (o["side"] == "SELL"):
                self.do(o, float(o["origQty"]), float(o["price"]))

    def answer(self, how: str, path: str, p: dict):
        if path == "/fapi/v1/time":
            return {"serverTime": int(time.time() * 1000)}
        if path == "/fapi/v1/exchangeInfo":
            f = [{"filterType": "PRICE_FILTER", "tickSize": "0.01"}, {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                 {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.001", "maxQty": "1000"}, {"filterType": "MIN_NOTIONAL", "notional": "5"}]
            kind = {"contractType": "PERPETUAL", "quoteAsset": "USDT", "status": "TRADING", "filters": f}
            return {"symbols": [{"symbol": c, **kind} for c in COINS]}
        if path == "/fapi/v1/ticker/bookTicker":
            return [{"symbol": c, "bidPrice": str(v * 0.9995), "askPrice": str(v * 1.0005)} for c, v in self.price.items()]
        if path == "/fapi/v1/klines":
            t, v = int(p["startTime"]), self.price[p["symbol"]]
            return [[t, v, v, v, v, 1, t + 1000, 1]] if t + 1000 < time.time() * 1000 else []
        if path == "/fapi/v1/positionSide/dual":
            return {"dualSidePosition": self.hedge}
        if path == "/fapi/v3/account":
            return {"totalMarginBalance": str(self.own), "totalMaintMargin": "10"}
        if path == "/fapi/v1/leverageBracket":
            steps = [{"bracket": 1, "initialLeverage": 75}, {"bracket": 2, "initialLeverage": 50}]
            return [{"symbol": c, "brackets": steps} for c in COINS]
        if path == "/fapi/v1/leverage":
            if int(p["leverage"]) > self.top:
                return {"code": -4028, "msg": "Leverage is not valid"}
            self.leverage[p["symbol"]] = int(p["leverage"])
            return {"symbol": p["symbol"], "leverage": int(p["leverage"])}
        if path == "/fapi/v1/marginType":
            if self.margin.get(p["symbol"]) == "CROSSED":
                return {"code": -4046, "msg": "No need to change margin type."}
            self.margin[p["symbol"]] = p["marginType"]
            return {"code": 200, "msg": "success"}
        if path == "/fapi/v3/positionRisk":
            return [{"symbol": c, "positionAmt": str(q)} for c, q in self.pos.items()]
        if path != "/fapi/v1/order":
            return {"code": -5000, "msg": path}
        key = p.get("newClientOrderId") or p["origClientOrderId"]
        if how == "GET":
            return self.orders.get(key) or {"code": -2013, "msg": "Order does not exist."}
        if how == "DELETE":
            if self.orders[key]["status"] != "NEW":
                return {"code": -2011, "msg": "Unknown order sent."}
            self.orders[key]["status"] = "CANCELED"
            return self.orders[key]
        if self.drop:                                              # never arrives
            self.drop -= 1
            return None
        if self.reject:
            return {"code": self.reject, "msg": "no"}
        self.sent += 1
        if p.get("reduceOnly") != "true" and float(p["quantity"]) * float(p["price"]) < 5:
            return {"code": -4164, "msg": "Order's notional must be no smaller than 5"}
        assert key not in self.orders, "the same order was sent twice"
        o = {"symbol": p["symbol"], "side": p["side"], "type": p["type"], "origQty": p["quantity"], "price": p.get("price", "0"),
             "status": "NEW", "executedQty": "0", "avgPrice": "0", "reduceOnly": p.get("reduceOnly") == "true"}
        have, q = self.pos.get(o["symbol"], 0), float(o["origQty"]) * (1 if o["side"] == "BUY" else -1)
        if o["reduceOnly"] and have * q >= 0:
            return {"code": -2022, "msg": "ReduceOnly Order is rejected."}
        self.orders[key] = o
        if p.get("timeInForce") != "GTC":
            part = round(float(o["origQty"]) * self.fill, 3)
            if part:
                self.do(o, part, self.price[o["symbol"]])
            if o["status"] != "FILLED":
                o["status"] = "EXPIRED"
        if self.lose:
            self.lose -= 1
            return None
        return o
