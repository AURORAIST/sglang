"""Native session KV ownership and pressure reclaim.

The MemT memory slot and the native KV slot share one safe session ID; this
package never enables radix sharing between different memory states.
"""
