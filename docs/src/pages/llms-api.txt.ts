/**
 * The compact API index: every public class, method and function with its
 * signature and one line each. It is generated from the package by
 * docs/tools/build_llms_api.py and ships inside it (`BEAM.llms_txt()`), so the
 * site serves the package's own copy instead of keeping a second one.
 */
import fs from 'node:fs';
import path from 'node:path';
import type { APIRoute } from 'astro';

export const GET: APIRoute = () => {
	const file = path.join(process.cwd(), '..', 'src', 'BEAM', 'llms.txt');
	return new Response(fs.readFileSync(file, 'utf8'), { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
};
