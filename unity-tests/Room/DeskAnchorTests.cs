using System;
using NUnit.Framework;
using OpenNeuro.Core.Room;

namespace OpenNeuro.UnityTests.Room
{
    public class DeskAnchorTests
    {
        [Test]
        public void GltfToUnityNegatesXIntoANewArray()
        {
            var p = new[] { 0.8, 0.74, -1.2 };
            var u = RoomFrame.GltfToUnity(p);
            Assert.That(u, Is.EqualTo(new[] { -0.8, 0.74, -1.2 }));
            Assert.That(p, Is.EqualTo(new[] { 0.8, 0.74, -1.2 }));
            Assert.That(u, Is.Not.SameAs(p));
        }

        [TestCase(0.0, 0.0)]
        [TestCase(12.0, 168.0)]
        [TestCase(30.0, 150.0)]
        [TestCase(90.0, 90.0)]
        [TestCase(179.0, 1.0)]
        [TestCase(179.999, 0.001)]
        public void YawTable(double gltf, double unity)
        {
            double r = RoomFrame.YawGltfToUnity(gltf);
            Assert.That(r, Is.EqualTo(unity).Within(1e-9));
            Assert.That(r, Is.GreaterThanOrEqualTo(0.0).And.LessThan(180.0));
        }

        [Test]
        public void YawIsAlwaysInRange()
        {
            for (double y = -720; y <= 720; y += 0.37)
            {
                double r = RoomFrame.YawGltfToUnity(y);
                Assert.That(r, Is.GreaterThanOrEqualTo(0.0).And.LessThan(180.0), "yaw " + y);
            }
        }

        [Test]
        public void YawByVectors()
        {
            for (int i = 0; i < 20; i++)
            {
                double y = i * 9.0 + 0.5;   // 0.5 .. 171.5 degrees
                double yr = y * Math.PI / 180.0;
                // the long side in glTF, then with X negated (Unity)
                double lx = -Math.Cos(yr), lz = -Math.Sin(yr);
                // Unity's Quaternion.Euler(0, θ, 0) applied to +X
                double t = RoomFrame.YawGltfToUnity(y) * Math.PI / 180.0;
                double ux = Math.Cos(t), uz = -Math.Sin(t);
                double dot = ux * lx + uz * lz;
                Assert.That(Math.Abs(dot), Is.EqualTo(1.0).Within(1e-12), "yaw " + y);
            }
        }

        [Test]
        public void AnchorFromRoomOk()
        {
            var a = RoomFrame.Anchor(RoomInfo.Parse(RoomInfoTests.Fixture("room_ok.json")));
            Assert.That(a.PositionUnity, Is.EqualTo(new[] { -0.8, 0.74, -1.2 }));
            Assert.That(a.YawUnityDeg, Is.EqualTo(168.0).Within(1e-9));
            Assert.That(a.SizeM, Is.EqualTo(new[] { 1.4, 0.7 }));
        }

        [Test]
        public void AnchorUsesTheDeskTopHeight()
        {
            var room = RoomInfo.Parse("{\"desk\": {\"height_m\": 0.75, \"center_m\": [1, 0.7, 2], \"size_m\": [1.2, 0.6], "
                + "\"yaw_deg\": 0, \"area_m2\": 0.72}}");
            var a = RoomFrame.Anchor(room);
            Assert.That(a.PositionUnity, Is.EqualTo(new[] { -1.0, 0.75, 2.0 }));
            Assert.That(room.Desk.CenterM, Is.EqualTo(new[] { 1.0, 0.7, 2.0 }));
        }

        [Test]
        public void AnchorOfNoDeskIsNull()
        {
            Assert.That(RoomFrame.Anchor(new RoomInfo { Warnings = new string[0] }), Is.Null);
            Assert.That(RoomFrame.Anchor(null), Is.Null);
        }

        [Test]
        public void LowDeskWarnsThenPassesPythonWarningsThrough()
        {
            var w = RoomFrame.ScaleWarnings(RoomInfo.Parse(RoomInfoTests.Fixture("room_low_desk.json")));
            Assert.That(w.Count, Is.EqualTo(2));
            Assert.That(w[0], Is.EqualTo("The desk comes out at 0.63 m; desks are usually about 0.74 m, so the scale may "
                                         + "be off by 18%. Measure the desk and re-fuse with --desk."));
            Assert.That(w[1], Is.EqualTo("scan warning from python"));
        }

        [Test]
        public void RoomOkHasNoWarnings()
        {
            Assert.That(RoomFrame.ScaleWarnings(RoomInfo.Parse(RoomInfoTests.Fixture("room_ok.json"))), Is.Empty);
        }

        [Test]
        public void DeskHeightFallsBackToTheDeskWhenCheckIsMissing()
        {
            var room = RoomInfo.Parse("{\"scaled_from\": \"ceiling\", \"desk\": {\"height_m\": 0.9, \"center_m\": [0, 0.9, 0], "
                + "\"size_m\": [1, 0.5], \"yaw_deg\": 0, \"area_m2\": 0.5}}");
            var w = RoomFrame.ScaleWarnings(room);
            Assert.That(w.Count, Is.EqualTo(1));
            StringAssert.Contains("0.90 m", w[0]);
            StringAssert.Contains("18%", w[0]);   // |0.74 / 0.9 - 1| = 0.178
        }

        [TestCase(2.0, true)]
        [TestCase(2.1, false)]
        [TestCase(2.7, false)]
        [TestCase(4.0, false)]
        [TestCase(4.35, true)]
        public void UnusualCeilingWhenScaledFromTheDesk(double ceiling, bool warns)
        {
            var room = new RoomInfo { ScaledFrom = "desk", CheckCeilingHeightM = ceiling, Warnings = new string[0] };
            var w = RoomFrame.ScaleWarnings(room);
            Assert.That(w.Count, Is.EqualTo(warns ? 1 : 0));
            if (warns)
                Assert.That(w[0], Is.EqualTo("The ceiling comes out at "
                    + ceiling.ToString("0.00", System.Globalization.CultureInfo.InvariantCulture)
                    + " m, which is unusual; check the desk height you gave."));
        }

        [Test]
        public void ToleranceIsAParameter()
        {
            var room = new RoomInfo { ScaledFrom = "ceiling", CheckDeskHeightM = 0.70, Warnings = new string[0] };
            Assert.That(RoomFrame.ScaleWarnings(room), Is.Empty);
            Assert.That(RoomFrame.ScaleWarnings(room, 0.74, 0.02).Count, Is.EqualTo(1));
        }
    }
}
