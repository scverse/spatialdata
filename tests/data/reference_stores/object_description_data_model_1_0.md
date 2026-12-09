<!-- Exported from src/spatialdata/datasets/reference/object_data_model_1_0.py by tools/reference_stores/generate.py --export-md-only. Do not edit. -->

# Reference object for data model 1.0

Every reference store of a storage format that encodes data model 1.0 holds this object:
storage format versions 0.1, 0.2, 0.3 and 0.4. It is a reference object *for* data model 1.0,
not the whole data model: it has one small element of each type, and uses only what every one of
those storage formats can store. For the data model itself, see the
[specification of data model 1.0](https://spatialdata-spec.scverse.org/data-model/1.0/data-model.html)
(tag [`data-model-1.0.1`](https://github.com/scverse/spatialdata-spec/tree/data-model-1.0.1)).

A reader can compare what it reads from a store with the values described here. They are frozen:
a new data model version gets a new reference object.

In Python, the object is `spatialdata.datasets.reference_object("1.0")`.

## The Shepp–Logan phantom

All elements are derived from the Shepp–Logan phantom, a model of a section through a human head
made of ten ellipses, from Table I of L. A. Shepp and B. F. Logan, "The Fourier Reconstruction of
a Head Section", *IEEE Transactions on Nuclear Science* 21(3), 21–43 (June 1974). See also
[Wikipedia](https://en.wikipedia.org/wiki/Shepp%E2%80%93Logan_phantom), which shows it.

The table below is derived from the paper's Table I, with these modifications:

- y and the angle are negated, so that y increases downward, as in images. The phantom then looks
  as it is usually shown: the larger ellipse d on the left, e at the top, h, i and j at the
  bottom. The angle turns from the x axis toward the y axis.
- The semi-axes are named by the axis they lie along before rotation (the paper's "major" and
  "minor" axes).
- The columns R, G and B are added: each ellipse's contribution to the three channels of the
  image.
- The column "used for" is added: the element that, besides the image, is derived from the
  ellipse.

Positions and lengths are in the paper's units: the phantom lies within the square from -1 to 1
in x and y.

| ellipse | centre x | centre y | semi-axis x | semi-axis y | angle (degrees) | grey level | R | G | B | used for |
|---|---|---|---|---|---|---|---|---|---|---|
| a | 0 | 0 | 0.69 | 0.92 | 0 | 2 | 255 | 255 | 255 | shapes `polygons`: skull, outside |
| b | 0 | 0.0184 | 0.6624 | 0.874 | 0 | -0.98 | -205 | -205 | -205 | shapes `polygons`: skull, hole |
| c | 0.22 | 0 | 0.11 | 0.31 | 18 | -0.02 | -50 | 0 | 0 | labels: label 1 |
| d | -0.22 | 0 | 0.16 | 0.41 | -18 | -0.02 | -50 | 0 | 0 | labels: label 2 |
| e | 0 | -0.35 | 0.21 | 0.25 | 0 | 0.01 | 100 | 0 | 0 | shapes `polygons`: bounding box |
| f | 0 | -0.1 | 0.046 | 0.046 | 0 | 0.01 | 0 | 100 | 0 | shapes `circles`, table |
| g | 0 | 0.1 | 0.046 | 0.046 | 0 | 0.01 | 0 | 100 | 0 | shapes `circles`, table |
| h | -0.08 | 0.605 | 0.046 | 0.023 | 0 | 0.01 | 0 | 0 | 100 | points; shapes `polygons`: bounding box |
| i | 0 | 0.605 | 0.023 | 0.023 | 0 | 0.01 | 0 | 0 | 100 | points; shapes `polygons`: bounding box |
| j | 0.06 | 0.605 | 0.023 | 0.046 | 0 | 0.01 | 0 | 0 | 100 | points; shapes `polygons`: bounding box |

The grey levels are the paper's; the image uses the R, G and B columns instead.

## Pixels and coordinate systems

The image and the labels are 64 × 64 pixels. The pixel in column *x_index* and row *y_index*
(both counted from 0, rows from the top) has its centre at

- x = -1 + (*x_index* + 0.5) / 32
- y = -1 + (*y_index* + 0.5) / 32

in the paper's units. So the top-left pixel is centred at (-0.984375, -0.984375), and the
bottom-right one at (0.984375, 0.984375). A pixel belongs to an ellipse when its centre lies
inside the ellipse or on its boundary.

Every element is in two coordinate systems, in which all elements line up:

- `global`: pixel units. The image and the labels are in it as they are (identity). The points
  and the shapes are translated by +1 in x and y, then scaled by 32.
- `scaled_as_in_paper`: the paper's units, with y downward. The points and the shapes are in it as
  they are (identity): their coordinates are in the paper's units. The image and the labels are
  scaled by 1/32, then translated by -1 in x and y.

## Image `image_multiscale`

The phantom as an image with three channels, `r`, `g` and `b`, of 64 × 64 pixels, as `uint8`. In
each channel, a pixel's value is the sum of that channel's column (R, G or B) over the ellipses
the pixel belongs to, and 0 outside all of them. This gives these colours (R, G, B):

- outside the phantom: (0, 0, 0)
- skull (inside a, outside b): (255, 255, 255)
- inside b only: (50, 50, 50)
- inside c or d: (0, 50, 50)
- inside e: (150, 50, 50)
- inside f or g: (50, 150, 50)
- inside h, i or j: (50, 50, 150)
- where ellipses overlap, their contributions add up: (100, 50, 50) where d and e overlap, and
  (150, 150, 50) where e and f overlap.

The image is multiscale: it also has a level downscaled by 2, of 32 × 32 pixels, computed by
spatialdata when the store was written.

Coordinate systems: `global` (identity) and `scaled_as_in_paper` (scale by 1/32, then translate
by -1), as above.

## Labels `labels_single_scale`

A label image of 64 × 64 pixels at a single scale, as `uint8`: 1 for the pixels that belong to
ellipse c, 2 for those that belong to ellipse d, and 0 (background) elsewhere. Ellipses c and d
don't overlap.

Coordinate systems: as the image.

## Points `points`

Three 2D points, the centres of ellipses h, i and j, in this order:

| x | y | `shape` | `ellipse_index` |
|---|---|---|---|
| -0.08 | 0.605 | ellipse | 7 |
| 0 | 0.605 | circle | 8 |
| 0.06 | 0.605 | ellipse | 9 |

`shape` is the feature column (categorical): "circle" when the ellipse's semi-axes are equal.
`ellipse_index` is the instance column: the ellipse's row in the phantom's table, counted from 0.
Both are declared in the element's metadata.

Coordinate systems: `global` (translate by +1, then scale by 32) and `scaled_as_in_paper`
(identity), as above.

## Shapes `circles`

Two circles: ellipses f and g, in this order, as points with a radius.

| index | x | y | radius |
|---|---|---|---|
| 0 | 0 | -0.1 | 0.046 |
| 1 | 0 | 0.1 | 0.046 |

The table annotates them.

Coordinate systems: as the points.

## Shapes `polygons`

Two multipolygons, in this order:

0. The skull: one polygon, with ellipse a as its outside and ellipse b as its hole. Each
   ellipse is drawn with 64 vertices, evenly spaced in angle: vertex *k* (from 0) is at
   x = centre x + semi-axis x · cos(2π*k*/64), y = centre y + semi-axis y · sin(2π*k*/64),
   rounded to 6 decimal places.
1. Two rectangles: the bounding box of ellipse e, and the bounding box of ellipses h, i and j
   together. Each box spans centre ± semi-axes of its ellipses; its corners are listed from
   (smallest x, smallest y), then increasing x, then increasing y:

   | box | x from | x to | y from | y to |
   |---|---|---|---|---|
   | e | -0.21 | 0.21 | -0.6 | -0.1 |
   | h, i, j | -0.126 | 0.083 | 0.559 | 0.651 |

Both are multipolygons, although the skull has one part: storage format 0.1 stores all shapes of
an element with one geometry type.

Coordinate systems: as the points.

## Table `table`

A table that annotates the shapes `circles`: one observation per circle, with the circle's
centre and radius as its three variables, as `float32`.

| observation | `region` | `instance_id` | `ellipse` | `centre_x` | `centre_y` | `radius` |
|---|---|---|---|---|---|---|
| "0" | circles | 0 | f | 0 | -0.1 | 0.046 |
| "1" | circles | 1 | g | 0 | 0.1 | 0.046 |

`region` (categorical) names the annotated element and `instance_id` the annotated circle (its
index in `circles`). `ellipse` (categorical) names the phantom's ellipse. `centre_x`, `centre_y`
and `radius` are the variables.

## The object

The elements above, under these names: images `image_multiscale`, labels `labels_single_scale`,
points `points`, shapes `circles` and `polygons`, and tables `table`.

The code that builds this object: [`src/spatialdata/datasets/reference/object_data_model_1_0.py`](https://github.com/scverse/spatialdata/blob/main/src/spatialdata/datasets/reference/object_data_model_1_0.py).
