package com.zima.launcher

import android.content.Intent
import android.net.Uri

/**
 * Turns a Zastor proposal into an Intent that opens a PREFILLED screen (dialer, SMS composer, mail composer,
 * browser). It is the app's job to show the proposal and only call startActivity after the user taps confirm.
 *
 * Deliberately narrow: only these four schemes, and none of the "skip the screen" extras (no EXTRA_SKIP_UI, no
 * ACTION_CALL, no auto-send). Anything else returns null and is not opened.
 */
object ProposalIntents {
    fun toIntent(p: ZastorClient.Proposal): Intent? {
        val uri = Uri.parse(p.uri)
        return when (uri.scheme) {
            "tel" -> Intent(Intent.ACTION_DIAL, uri)                 // opens the dialer; the user presses call
            "sms" -> Intent(Intent.ACTION_SENDTO, uri)               // opens the composer; the user presses send
            "mailto" -> Intent(Intent.ACTION_SENDTO, uri)
            "https" -> Intent(Intent.ACTION_VIEW, uri)
            else -> null
        }
    }
}
