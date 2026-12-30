#!/usr/bin/env python3
"""Update a Duck DNS IPv4 record using a private JSON configuration."""
import argparse
import ipaddress
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    try:
        with args.config.open(encoding='utf-8') as stream:
            if args.config.stat().st_mode & 0o077:
                parser.error('Duck DNS config permissions must be 600')
            config = json.load(stream)
        domain, token = config['domain'], config['token']
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,62}', domain) or not re.fullmatch(r'[A-Za-z0-9-]{20,128}', token):
            parser.error('Invalid Duck DNS subdomain or token')
        address = config.get('ipv4') or ''
        if address and not ipaddress.IPv4Address(address).is_global:
            parser.error('An explicit IPv4 address must be globally routable')
        query = urllib.parse.urlencode({'domains': domain, 'token': token, 'ip': address})
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open('https://www.duckdns.org/update?' + query, timeout=15) as response:
            if response.read(32).strip() != b'OK':
                parser.exit(1, 'Duck DNS rejected the update. Verify the account and subdomain.\n')
    except (OSError, ValueError, TypeError, KeyError):
        parser.exit(1, 'Duck DNS update failed. Check the private config and outbound HTTPS.\n')
    print(f'Duck DNS updated: {domain}.duckdns.org')


if __name__ == '__main__':
    main()
