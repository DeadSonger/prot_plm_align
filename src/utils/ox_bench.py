import re
from collections import namedtuple

prot_info_regexp = r'/(?:[^/]+/)*/?(?P<filename>[a-z0-9]+\.ent) (?P<prot_id>[^ ]+) { (?P<chain_id>.) (?P<index_start>\d+) (.) to (.) (?P<index_end>\d+) (.).*'
prot_id_regexp = r'>(?P<prot_id>[^ ]+).*'

class PeroteinInfo:
    def __init__(self, filename, chain_id, start_index, end_index):
        self.filename = filename
        self.chain_id = chain_id
        self.start_index = start_index
        self.end_index = end_index
        self.sequence = ''
        self.indicies = []
        self._res_id = 0

    def append_resudie(self, val):
        if val == ' ':
            self.sequence += '.'
            self.indicies.append(-1)
        else:
            self.sequence += val
            self.indicies.append(self._res_id)
            self._res_id += 1

class OxBenchAlignment:
    def __init__(self, filename):
        with open(filename, 'r') as f:
            lines = f.readlines()

        self._prot_info = dict()
        self._id_index = dict()
        id_index = 0

        index = 0
        while index < len(lines):
            if not lines[index].strip():
                index += 1
                continue

            if lines[index].startswith('#'):
                index += 1
                continue

            if lines[index].startswith('>'):
                match = re.match(prot_id_regexp, lines[index])
                if match:
                    prot_id = match['prot_id']
                    if prot_id in self._prot_info:
                        self._id_index[prot_id] = id_index
                    id_index += 1
                index += 1
                continue

            match = re.match(prot_info_regexp, lines[index])
            if match:
                prot_info = PeroteinInfo(
                    match['filename'],
                    match['chain_id'] if match['chain_id'] != '_' else None,
                    int(match['index_start']) - 1,
                    int(match['index_end'])
                )
                self._prot_info[match['prot_id']] = prot_info

                while '}' not in lines[index]:
                    index += 1
                index += 1
                continue

            if lines[index].startswith('*'):
                index += 1
                while not lines[index].startswith('*'):
                    for prot_id, idx in self._id_index.items():
                        self._prot_info[prot_id].append_resudie(lines[index][idx])
                    index += 1
                index += 1
                continue
            index += 1
            
    def get_pdb_datas(self):
        return dict(
            (pi.filename[:7], pi) for pi in self._prot_info.values()
        )
