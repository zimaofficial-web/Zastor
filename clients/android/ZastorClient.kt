package com.zima.launcher

import java.net.HttpURLConnection
import java.net.URL
import org.json.JSONObject

/**
 * Talks to the Zastor API on this phone's localhost (reached over `adb reverse`, see README.md).
 * Blocking: call it from a background thread, never the UI thread.
 *
 * The token is NOT in the code or the repository: the user types it in once and the app keeps it in its own
 * private storage. It is only ever sent as a request header, and only to 127.0.0.1.
 */
class ZastorClient(
    private val token: () -> String,
    private val port: Int = 8765,
) {
    data class Citation(val n: Int, val title: String, val source: String, val license: String)

    data class Reply(
        val text: String,
        val source: String,          // "zastor" | "fallback" | "none"
        val usedFallback: Boolean,
        val citations: List<Citation>,
    )

    /** A prefilled screen the user may open. The app must show it and wait for a tap: see ProposalIntents. */
    data class Proposal(val kind: String, val label: String, val uri: String)

    class ZastorException(message: String) : Exception(message)

    /** Ask a question. The outside model is used only if `allowFallback` is true for this one question. */
    fun ask(question: String, allowFallback: Boolean = false): Reply {
        val body = JSONObject().put("question", question).put("allow_fallback", allowFallback)
        val j = post("/v1/ask", body)
        val cites = j.optJSONArray("citations")
        val list = (0 until (cites?.length() ?: 0)).map {
            val c = cites!!.getJSONObject(it)
            Citation(c.optInt("n"), c.optString("title"), c.optString("source"), c.optString("license"))
        }
        return Reply(j.optString("text"), j.optString("source", "none"), j.optBoolean("used_fallback"), list)
    }

    /** Turn a typed command (/call, /sms, /email, /open) into a proposal. Nothing is done by this call. */
    fun action(text: String): Proposal {
        val p = post("/v1/action", JSONObject().put("text", text)).getJSONObject("proposal")
        return Proposal(p.getString("kind"), p.getString("label"), p.getString("uri"))
    }

    private fun post(path: String, body: JSONObject): JSONObject {
        val t = token()
        if (t.length < 16) throw ZastorException("Set the Zastor token first")
        val c = URL("http://127.0.0.1:$port$path").openConnection() as HttpURLConnection
        try {
            c.requestMethod = "POST"
            c.instanceFollowRedirects = false          // never be sent somewhere else with the token
            c.connectTimeout = 3000
            c.readTimeout = 60000
            c.doOutput = true
            c.setRequestProperty("Authorization", "Bearer $t")
            c.setRequestProperty("Content-Type", "application/json")
            c.outputStream.use { it.write(body.toString().toByteArray()) }
            val code = c.responseCode
            val stream = if (code in 200..299) c.inputStream else c.errorStream
            val text = stream?.bufferedReader()?.use { it.readText().take(64 * 1024) } ?: ""
            val json = try { JSONObject(text) } catch (e: Exception) { JSONObject() }
            if (code !in 200..299) {
                throw ZastorException(
                    when (code) {
                        401 -> "Wrong Zastor token"
                        else -> json.optString("error", "Zastor error $code")
                    }
                )
            }
            return json
        } catch (e: ZastorException) {
            throw e
        } catch (e: java.io.IOException) {
            throw ZastorException("Zastor is not reachable (is `adb reverse` active and the server running?)")
        } finally {
            c.disconnect()
        }
    }
}
